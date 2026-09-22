"""One official lowering, with logical and final-device checkpoints, no codegen."""

from dataclasses import asdict, dataclass
from contextvars import ContextVar
from enum import Enum
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time
from typing import Any

from tilesight_for_tilelang.contracts import canonical_json, content_digest


_ACTIVE_CAPTURE_ERRORS = ContextVar("tilelang_capture_integrity_errors", default=None)


class CaptureError(ValueError):
    def __init__(self, code, message):
        self.code = code
        super().__init__(f"{code}: {message}")
        errors = _ACTIVE_CAPTURE_ERRORS.get()
        if errors is not None:
            # TVM FFI can reconstruct custom Python exceptions as RuntimeError.
            # Keep typed integrity failures without parsing their rendered message.
            errors.append(self)


def sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


def _retain_failure(error, artifacts, config, passes):
    error.artifacts = artifacts
    error.capture_diagnostic = {"schema_version": "kernel-ir-capture/v2", "status": "failed",
        "error_code": getattr(error, "code", None), "reason": str(error), "compile_identity": config,
        "artifact_sha256": {name: sha(data) for name, data in artifacts}, "passes": list(passes),
        "gpu_execution": False, "codegen": False}


def plain_text(value):
    # TVM FFI String may remain a str subclass after str(value).
    if isinstance(value, Enum):
        value = value.value
    return str(value).encode("utf-8").decode("utf-8")


def _target_without_host(target):
    from tilelang import tvm
    return tvm.target.Target({str(k): v for k, v in target.export().items() if str(k) != "host"})


def _plain(value):
    if isinstance(value, Enum):
        return _plain(value.value)
    if value is None or type(value) in (str, int, float, bool):
        return value
    if isinstance(value, (list, tuple)) or type(value).__name__ == "Array":
        return [_plain(v) for v in value]
    if hasattr(value, "items"):
        return {plain_text(k): _plain(v) for k, v in value.items()}
    if type(value).__name__ in {"IntImm", "FloatImm"}:
        return value.value
    if type(value).__name__ == "String":
        return plain_text(value)
    raise CaptureError("COMPILE_CONFIG_UNSUPPORTED", f"non-JSON option type {type(value).__name__}")


@lru_cache(maxsize=1)
def compiler_identity():
    import tilelang
    from tilelang import tvm
    root = Path(tilelang.__file__).resolve().parent
    # Fingerprint the installed pipeline and libraries, not a user-supplied version label.
    paths = list(root.rglob("*.py")) + list(root.rglob("*.so")) + list(root.rglob("*.dll"))
    files = [(p.relative_to(root).as_posix(), hashlib.sha256(p.read_bytes()).hexdigest())
             for p in sorted(paths)]
    from tilelang.libinfo import find_lib_path
    library = Path(find_lib_path("tilelang"))
    files.append(("loaded_tilelang_library", hashlib.sha256(library.read_bytes()).hexdigest()))
    get_info = tvm.get_global_func("support.GetLibInfo", allow_missing=True)
    info = {} if get_info is None else get_info()
    tvm_root = Path(tvm.__file__).resolve().parent
    tvm_files = [(p.relative_to(tvm_root).as_posix(), hashlib.sha256(p.read_bytes()).hexdigest())
                 for p in sorted(tvm_root.rglob("*.py"))]
    from tvm import base as tvm_base
    native_libraries = {}
    for name in ("_LIB", "_LIB_RUNTIME"):
        loaded = getattr(tvm_base, name, None)
        path = Path(loaded._name).resolve() if loaded is not None else None
        if path is None or not path.is_file():
            raise CaptureError("COMPILER_IDENTITY_UNRESOLVED", "loaded TVM library path is unavailable")
        native_libraries[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    return {"tilelang_version": tilelang.__version__, "tvm_version": tvm.__version__,
            "tvm_build": {plain_text(k): plain_text(v) for k, v in info.items()},
            "installed_tvm_python_digest": content_digest(tvm_files),
            "loaded_tvm_libraries": native_libraries,
            "installed_tilelang_digest": content_digest(files)}


def compile_identity(prim_func, *, builder=None, target=None, target_host=None,
                     pass_configs=None, compile_flags=None, opt_level=3):
    from tilelang import tvm
    from tilelang.engine.lower import canon_target_host
    if type(opt_level) is not int or opt_level != 3:
        raise CaptureError("COMPILE_CONFIG_INVALID", "the supported TileLang runtime fixes opt_level=3")
    jit_target = getattr(builder, "target", None)
    ir_target = (prim_func.attrs or {}).get("target")
    candidates = [(name, value) for name, value in
                  (("request", target), ("builder", jit_target), ("prim_func", ir_target))
                  if value is not None and str(value) != "auto"]
    if not candidates:
        raise CaptureError("COMPILE_TARGET_REQUIRED", "pass an explicit target with an architecture")
    targets = [(name, tvm.target.Target(value)) for name, value in candidates]
    selected = targets[0][1]
    if str(selected.kind.name) != "cuda" or not selected.attrs.get("arch"):
        raise CaptureError("COMPILE_TARGET_UNSUPPORTED", "an explicit CUDA architecture is required")
    for name, candidate in targets[1:]:
        if str(_target_without_host(candidate)) != str(_target_without_host(selected)):
            raise CaptureError("COMPILE_CONFIG_CONFLICT", f"target from {name} differs from {targets[0][0]}")
    jit_host = getattr(builder, "target_host", None)
    host_candidates = [(name, value) for name, value in
                       (("request", target_host), ("builder", jit_host),
                        *((name + ".target.host", target.host) for name, target in targets)) if value is not None]
    hosts = [(name, tvm.target.Target(value)) for name, value in host_candidates]
    if any(str(value) != str(hosts[0][1]) for _, value in hosts[1:]):
        raise CaptureError("COMPILE_CONFIG_CONFLICT", "target_host sources disagree")
    host = tvm.target.Target(canon_target_host(selected, hosts[0][1] if hosts else None))
    attr_config = _plain((prim_func.attrs or {}).get("tilelang_pass_configs", {}))
    declared = _plain(getattr(builder, "pass_configs", None) or {})
    requested = _plain(pass_configs or {})
    config, config_sources = {}, {}
    for origin, options in (("prim_func", attr_config), ("builder", declared), ("request", requested)):
        if not isinstance(options, dict):
            raise CaptureError("COMPILE_CONFIG_INVALID", "pass_configs must be an object")
        for key, value in options.items():
            if key in config and config[key] != value:
                raise CaptureError("COMPILE_CONFIG_CONFLICT", f"pass option {key} conflicts with {origin}")
            config[key] = value
            config_sources.setdefault(key, []).append(origin)
    flags = _plain(getattr(builder, "compile_flags", None) or [])
    if compile_flags is not None:
        supplied = _plain(compile_flags)
        if flags and flags != supplied:
            raise CaptureError("COMPILE_CONFIG_CONFLICT", "compile_flags differ from builder")
        flags = supplied
    if not isinstance(flags, list) or any(type(f) is not str for f in flags):
        raise CaptureError("COMPILE_CONFIG_INVALID", "compile_flags must be a list of strings")
    attr_flags = _plain((prim_func.attrs or {}).get("tilelang_compile_flags", []))
    if not isinstance(attr_flags, list) or any(type(f) is not str for f in attr_flags):
        raise CaptureError("COMPILE_CONFIG_INVALID", "PrimFunc compile_flags must be a list of strings")
    # This is the fixed compiler's ordered concatenation, not set deduplication.
    external_flags = flags
    pass_flags = config.get("tl.device_compile_flags", [])
    if not isinstance(pass_flags, list) or any(type(f) is not str for f in pass_flags):
        raise CaptureError("COMPILE_CONFIG_INVALID", "device pass flags must be a list of strings")
    flags = pass_flags + attr_flags + external_flags
    if flags:
        config["tl.device_compile_flags"] = flags
    effective = {"target": _plain(_target_without_host(selected).export()), "target_host": _plain(host.export()),
                 "opt_level": opt_level, "pass_configs": config, "compile_flags": flags,
                 "compiler": compiler_identity(), "capture_schema": "kernel-ir-capture/v2",
                 "environment": {k: v for k, v in sorted(os.environ.items())
                                 if k.startswith(("TILELANG_", "TVM_"))},
                 "option_sources": {"target": [name for name, _ in targets],
                                    "target_host": ([name for name, _ in hosts] if any(".target.host" in name for name, _ in hosts)
                                                    else "explicit_or_builder" if target_host or jit_host else "tilelang_default"),
                                    "pass_configs": config_sources,
                                    "compile_flags": {**({"pass_config": pass_flags} if pass_flags else {}),
                                                      "prim_func": attr_flags, "external": external_flags},
                                    "unspecified_pass_options": "installed_compiler_defaults"}}
    return effective, selected, host


def normalize_threads(func, tvm):
    extents = {}
    def post(node):
        if isinstance(node, tvm.tirx.AttrStmt) and str(node.attr_key) == "thread_extent":
            iv = node.node
            if not isinstance(iv, tvm.tirx.IterVar) or not iv.thread_tag:
                raise CaptureError("THREAD_BINDING_INVALID", "thread_extent lacks a typed axis")
            tag = str(iv.thread_tag)
            if tag in extents and not tvm.ir.structural_equal(extents[tag], node.value):
                raise CaptureError("THREAD_BINDING_CONFLICT", tag)
            extents[tag] = node.value
            binding = tvm.tirx.IterVar(tvm.ir.Range.from_min_extent(0, node.value), iv.var,
                                     tvm.tirx.IterVar.ThreadIndex, iv.thread_tag)
            return tvm.tirx.For(iv.var, 0, node.value, tvm.tirx.ForKind.THREAD_BINDING,
                                node.body, thread_binding=binding)
        return node
    return func.with_body(tvm.tirx.stmt_functor.ir_transform(func.body, None, post, ["tirx.AttrStmt"]))


@dataclass(frozen=True)
class CapturedKernelIR:
    source_prim_func: Any
    middle_prim_func: Any
    source_module: Any
    middle_module: Any
    host_module: Any
    device_module: Any
    device_selection: Any
    selection_diagnostic_json: str
    middle_launch_path: str
    compile_identity_json: str
    artifacts: tuple[tuple[str, str], ...]
    pass_names: tuple[str, ...]
    seconds: tuple[tuple[str, float], ...]
    object_snapshots: tuple[tuple[str, str], ...]
    lowering_failure_json: str | None = None

    @property
    def host_prim_func(self):
        from .capture_selection import selected_function
        return None if self.device_selection is None else selected_function(self.host_module, self.device_selection.host_global)

    @property
    def device_prim_func(self):
        from .capture_selection import selected_function
        return None if self.device_selection is None else selected_function(self.device_module, self.device_selection.device_global)

    @property
    def host_launch(self):
        from .capture_selection import selected_launch
        return None if self.device_selection is None else selected_launch(self.host_module, self.device_selection)

    @property
    def artifact_hashes(self):
        return tuple((name, sha(data)) for name, data in self.artifacts)

    def payload(self):
        payload = {"schema_version": "kernel-ir-capture/v2", "compile_identity": json.loads(self.compile_identity_json),
                "artifact_sha256": dict(self.artifact_hashes), "passes": list(self.pass_names),
                "seconds": dict(self.seconds), "gpu_execution": False, "codegen": False,
                "device_selection": None if self.device_selection is None else asdict(self.device_selection),
                "selection_diagnostic": json.loads(self.selection_diagnostic_json), "middle_launch_path": self.middle_launch_path,
                "persistent_cache": "disabled"}
        if self.lowering_failure_json is not None:
            payload.update(schema_version="kernel-ir-capture/v3", lowering_status="failed_after_middle",
                           model_source="middle_ir", lowering_failure=json.loads(self.lowering_failure_json))
        return payload

    def verify(self):
        """Do not permit stale checkpoint JSON to attest replaced live IR objects."""
        from tilelang import tvm
        snapshots = dict(self.object_snapshots)
        objects = (("source_prim_func", self.source_prim_func), ("source", self.source_module),
                                   ("middle", self.middle_module),
                                   ("normalized", self.middle_prim_func),
                                   ("host", self.host_module), ("device", self.device_module))
        partial = self.lowering_failure_json is not None
        if partial:
            if self.host_module is not None or self.device_module is not None or self.device_selection is not None:
                raise CaptureError("CAPTURE_OBJECT_MISMATCH", "partial capture cannot carry final device artifacts")
            objects = objects[:-2]
        if set(snapshots) != {name for name, _ in objects}:
            raise CaptureError("CAPTURE_OBJECT_MISMATCH", "snapshot inventory differs from capture state")
        for checkpoint, actual in objects:
            # Exact reserialization of the same immutable live object. Do not
            # use save/load structural_equal: layout-map free variables do not
            # roundtrip under map_free_vars=False in this compiler version.
            if tvm.ir.save_json(actual) != snapshots[checkpoint]:
                raise CaptureError("CAPTURE_OBJECT_MISMATCH", checkpoint)
        from .capture_selection import middle_launch_path, optional_device_selection
        if len(self.source_module.functions) != 1 or tvm.ir.save_json(next(iter(self.source_module.functions.values()))) != snapshots["source_prim_func"]:
            raise CaptureError("CAPTURE_OBJECT_MISMATCH", "source PrimFunc differs from complete source module root")
        artifacts = dict(self.artifacts)
        expected_artifacts = {"source", "middle", "normalized", "lowering_failure"} if partial else {"source", "middle", "normalized", "host", "device"}
        if set(artifacts) != expected_artifacts or len(artifacts) != len(self.artifacts):
            raise CaptureError("CAPTURE_OBJECT_MISMATCH", "artifact inventory differs from capture state")
        for name in (("source", "middle") if partial else ("source", "middle", "host", "device")):
            if artifacts[name] != snapshots[name]:
                raise CaptureError("CAPTURE_OBJECT_MISMATCH", "artifact differs from module snapshot: " + name)
        normalized = tvm.ir.save_json(tvm.IRModule({"main": self.middle_prim_func}))
        if artifacts["normalized"] != normalized:
            raise CaptureError("CAPTURE_OBJECT_MISMATCH", "normalized artifact differs from live IR")
        mid = next(iter(self.middle_module.functions.values()))
        if len(self.middle_module.functions) != 1 or tvm.ir.save_json(normalize_threads(mid, tvm)) != snapshots["normalized"]:
            raise CaptureError("CAPTURE_OBJECT_MISMATCH", "normalized middle differs from raw middle root")
        if middle_launch_path(mid) != self.middle_launch_path:
            raise CaptureError("CAPTURE_OBJECT_MISMATCH", "middle launch scope changed")
        if partial:
            failure = json.loads(self.lowering_failure_json)
            if (self.lowering_failure_json != canonical_json(failure)
                    or artifacts["lowering_failure"] != self.lowering_failure_json
                    or failure.get("middle_sha256") != sha(artifacts["middle"])
                    or set(failure) != {"exception_type", "reason", "pass_name", "middle_sha256"}
                    or any(type(failure[key]) is not str or not failure[key]
                           for key in ("exception_type", "reason", "pass_name"))
                    or json.loads(self.compile_identity_json).get("capture_schema") != "kernel-ir-capture/v3"):
                raise CaptureError("CAPTURE_OBJECT_MISMATCH", "invalid partial lowering evidence")
            selection, diagnostic = None, _partial_device_diagnostic(failure)
        else:
            selection, diagnostic = optional_device_selection(self.host_module, self.device_module)
        if selection != self.device_selection or diagnostic != self.selection_diagnostic_json:
            raise CaptureError("CAPTURE_OBJECT_MISMATCH", "host/device selection changed")


def _partial_device_diagnostic(failure):
    return canonical_json({"reason_code": "LOWERING_AFTER_MIDDLE_FAILED",
        "reason": f"{failure['exception_type']} at {failure['pass_name']}: {failure['reason']}; "
                  "model uses middle IR only; executable kernel and runtime association are not established",
        "host_functions": None, "device_functions": None})


def capture_kernel_ir(prim_func, *, builder=None, ir_module=None, prim_func_name=None,
                      target=None, target_host=None, pass_configs=None, compile_flags=None,
                      opt_level=3, progress=None):
    """Lower native IR once and retain separate, read-only source evidence.

    TileLang may mutate the supplied native objects. Returned source objects
    are JSON evidence snapshots, not reusable compilation inputs or the caller's
    objects; obtain fresh native IR from the builder for another compilation.
    """
    from tilelang import tvm
    from tilelang.engine.lower import lower_to_host_device_ir
    start = time.perf_counter()
    config, target_obj, host_obj = compile_identity(
        prim_func, builder=builder, target=target, target_host=target_host,
        pass_configs=pass_configs, compile_flags=compile_flags, opt_level=opt_level)
    if ir_module is not None:
        # Keep module attributes and global definitions. Multiple roots are not inferred.
        functions = list(ir_module.functions.items())
        if len(functions) != 1:
            raise CaptureError("CAPTURE_MODULE_UNSUPPORTED", "multiple global definitions require an explicit validated call closure")
        if not tvm.ir.structural_equal(functions[0][1], prim_func, map_free_vars=False):
            raise CaptureError("CAPTURE_MODULE_ROOT_CONFLICT", "selected PrimFunc differs from the supplied module root")
        module = ir_module
    else:
        name = prim_func_name or str((prim_func.attrs or {}).get("global_symbol", "main"))
        module = tvm.IRModule({name: prim_func})
    source_json = tvm.ir.save_json(module)
    # Compile the native input: copying it through JSON destroys canonical
    # identities used by TileLang Layout. Snapshot only the source evidence;
    # it must never be reused as compiler input. Official passes may mutate
    # the caller's objects, but cannot mutate this independent evidence.
    source_module = tvm.ir.load_json(source_json)
    source_prim_func = next(iter(source_module.functions.values()))
    if tvm.ir.save_json(source_module) != source_json:
        raise CaptureError("CAPTURE_OBJECT_MISMATCH", "source evidence JSON roundtrip differs")
    snapshots, passes, active_passes = [], [], []
    @tvm.ir.instrument.pass_instrument
    class Capture:
        def run_before_pass(self, mod, info):
            passes.append(str(info.name))
            active_passes.append(str(info.name))
            if info.name.split(".")[-1] == "LowerTileOp":
                snapshots.append(tvm.ir.save_json(mod))
                if len(snapshots) > 1:
                    raise CaptureError("CAPTURE_CHECKPOINT_AMBIGUOUS", "multiple LowerTileOp checkpoints")
        def run_after_pass(self, mod, info):
            if active_passes and active_passes[-1] == str(info.name):
                active_passes.pop()
    if progress:
        progress("lowering")
    failure = None
    host = device = None
    integrity_errors = []
    capture_token = _ACTIVE_CAPTURE_ERRORS.set(integrity_errors)
    try:
        with tvm.transform.PassContext(opt_level=opt_level, config=config["pass_configs"], instruments=[Capture()]), target_obj:
            host, device, _, actual_target, actual_host = lower_to_host_device_ir(module, target=target_obj, target_host=host_obj)
        if integrity_errors:
            raise integrity_errors[0]
    except Exception as error:
        artifacts = (("source", source_json),) + tuple(
            ("middle" if len(snapshots) == 1 else f"middle_candidate_{i}", value)
            for i, value in enumerate(snapshots))
        _retain_failure(error, artifacts, config, passes)
        if integrity_errors:
            _retain_failure(integrity_errors[0], artifacts, config, passes)
            if integrity_errors[0] is error:
                raise
            raise integrity_errors[0] from error
        # Never recover before the checkpoint or from an ambiguous/invalid capture.
        # Only optional *later* compiler work is abandoned; model input stays middle IR.
        if len(snapshots) != 1 or isinstance(error, CaptureError):
            raise
        failure = {"exception_type": type(error).__name__, "reason": str(error) or type(error).__name__,
                   "pass_name": active_passes[-1] if active_passes else "lower_to_host_device_ir.return",
                   "middle_sha256": sha(snapshots[0])}
        config["capture_schema"] = "kernel-ir-capture/v3"
    finally:
        _ACTIVE_CAPTURE_ERRORS.reset(capture_token)
    lowered = time.perf_counter()
    if len(snapshots) != 1:
        error = CaptureError("CAPTURE_CHECKPOINT_MISSING", "expected one pre-LowerTileOp checkpoint")
        _retain_failure(error, (("source", source_json), ("host", tvm.ir.save_json(host)), ("device", tvm.ir.save_json(device))), config, passes)
        raise error
    middle = tvm.ir.load_json(snapshots[0])
    final_artifacts = (("host", tvm.ir.save_json(host)), ("device", tvm.ir.save_json(device))) if failure is None else (
        ("lowering_failure", canonical_json(failure)),)
    raw_artifacts = (("source", source_json), ("middle", snapshots[0]), *final_artifacts)
    from .capture_selection import middle_launch_path, optional_device_selection
    try:
        if len(middle.functions) != 1:
            raise CaptureError("MIDDLE_MODULE_UNSUPPORTED", "expected one selected middle PrimFunc")
        mid = next(iter(middle.functions.values()))
        launch_path = middle_launch_path(mid)
        normalized = normalize_threads(mid, tvm)
        selection, diagnostic = optional_device_selection(host, device) if failure is None else (None, _partial_device_diagnostic(failure))
    except CaptureError as error:
        _retain_failure(error, raw_artifacts, config, passes)
        raise
    artifacts = (("source", source_json), ("middle", snapshots[0]),
                 ("normalized", tvm.ir.save_json(tvm.IRModule({"main": normalized}))),
                 *final_artifacts)
    if failure is None:
        config["target"] = _plain(_target_without_host(actual_target).export())
        config["target_host"] = _plain(actual_host.export())
    if tvm.ir.save_json(source_module) != source_json:
        raise CaptureError("CAPTURE_OBJECT_MISMATCH", "source evidence changed during lowering")
    objects = (("source_prim_func", source_prim_func), ("source", source_module), ("middle", middle),
               ("normalized", normalized))
    if failure is None:
        objects += (("host", host), ("device", device))
    return CapturedKernelIR(source_prim_func, normalized, source_module, middle, host, device, selection, diagnostic, launch_path,
                            canonical_json(config), artifacts, tuple(passes),
                            (("lowering", lowered-start), ("capture_normalization", time.perf_counter()-lowered)),
                            tuple((name, tvm.ir.save_json(func)) for name, func in objects),
                            None if failure is None else canonical_json(failure))
