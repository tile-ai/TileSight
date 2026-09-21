"""One official lowering, with logical and final-device checkpoints, no codegen."""

from dataclasses import dataclass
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


class CaptureError(ValueError):
    def __init__(self, code, message):
        self.code = code
        super().__init__(f"{code}: {message}")


def sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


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
                 "compiler": compiler_identity(), "capture_schema": "kernel-ir-capture/v1",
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
    host_prim_func: Any
    device_prim_func: Any
    host_launch: Any
    compile_identity_json: str
    artifacts: tuple[tuple[str, str], ...]
    pass_names: tuple[str, ...]
    seconds: tuple[tuple[str, float], ...]
    object_snapshots: tuple[tuple[str, str], ...]

    @property
    def artifact_hashes(self):
        return tuple((name, sha(data)) for name, data in self.artifacts)

    def payload(self):
        return {"schema_version": "kernel-ir-capture/v1", "compile_identity": json.loads(self.compile_identity_json),
                "artifact_sha256": dict(self.artifact_hashes), "passes": list(self.pass_names),
                "seconds": dict(self.seconds), "gpu_execution": False, "codegen": False,
                "persistent_cache": "disabled"}

    def verify(self):
        """Do not permit stale checkpoint JSON to attest replaced live IR objects."""
        from tilelang import tvm
        snapshots = dict(self.object_snapshots)
        for checkpoint, actual in (("source", self.source_prim_func),
                                   ("normalized", self.middle_prim_func),
                                   ("host", self.host_prim_func), ("device", self.device_prim_func)):
            # Exact reserialization of the same immutable live object. Do not
            # use save/load structural_equal: layout-map free variables do not
            # roundtrip under map_free_vars=False in this compiler version.
            if tvm.ir.save_json(actual) != snapshots[checkpoint]:
                raise CaptureError("CAPTURE_OBJECT_MISMATCH", checkpoint)
        matching = []
        def visit(node):
            if isinstance(node, tvm.tirx.Call) and tvm.ir.structural_equal(node, self.host_launch, map_free_vars=True):
                matching.append(node)
        tvm.tirx.stmt_functor.post_order_visit(self.host_prim_func.body, visit)
        if len(matching) != 1:
            raise CaptureError("CAPTURE_OBJECT_MISMATCH", "host launch does not belong to saved host")


def capture_kernel_ir(prim_func, *, builder=None, ir_module=None, prim_func_name=None,
                      target=None, target_host=None, pass_configs=None, compile_flags=None,
                      opt_level=3, progress=None):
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
    snapshots, passes = [], []
    @tvm.ir.instrument.pass_instrument
    class Capture:
        def run_before_pass(self, mod, info):
            passes.append(str(info.name))
            if info.name.split(".")[-1] == "LowerTileOp":
                snapshots.append(tvm.ir.save_json(mod))
                if len(snapshots) > 1:
                    raise CaptureError("CAPTURE_CHECKPOINT_AMBIGUOUS", "multiple LowerTileOp checkpoints")
    if progress:
        progress("lowering")
    with tvm.transform.PassContext(opt_level=opt_level, config=config["pass_configs"], instruments=[Capture()]), target_obj:
        host, device, _, actual_target, actual_host = lower_to_host_device_ir(module, target=target_obj, target_host=host_obj)
    lowered = time.perf_counter()
    if len(snapshots) != 1:
        raise CaptureError("CAPTURE_CHECKPOINT_MISSING", "expected one pre-LowerTileOp checkpoint")
    middle = tvm.ir.load_json(snapshots[0])
    if len(middle.functions) != 1 or len(device.functions) != 1 or len(host.functions) != 1:
        raise CaptureError("DEVICE_KERNEL_AMBIGUOUS", "single source/host/device kernel association required")
    mid = list(middle.functions.values())[0]
    host_func = list(host.functions.values())[0]
    device_func = list(device.functions.values())[0]
    symbol = plain_text((device_func.attrs or {}).get("global_symbol", ""))
    if not symbol or int((device_func.attrs or {}).get("calling_conv", -1)) != 2:
        raise CaptureError("DEVICE_KERNEL_INVALID", "missing device launch calling convention or symbol")
    launches = []
    def visit(node):
        if isinstance(node, tvm.tirx.Call) and getattr(node.op, "name", "").split(".")[-1] == "tvm_call_packed":
            if node.args and isinstance(node.args[0], tvm.tirx.StringImm) and node.args[0].value == symbol:
                launches.append(node)
    tvm.tirx.stmt_functor.post_order_visit(host_func.body, visit)
    if len(launches) != 1:
        raise CaptureError("DEVICE_LAUNCH_AMBIGUOUS", "expected one exact-symbol host packed launch")
    tags = tuple(map(plain_text, (device_func.attrs or {}).get("tirx.kernel_launch_params", ())))
    if len(set(tags)) != len(tags) or len(launches[0].args) != 1 + len(device_func.params) + len(tags):
        raise CaptureError("DEVICE_LAUNCH_ABI_CONFLICT", "packed argument count or launch tags conflict")
    normalized = normalize_threads(mid, tvm)
    artifacts = (("source", source_json), ("middle", snapshots[0]),
                 ("normalized", tvm.ir.save_json(tvm.IRModule({"main": normalized}))),
                 ("host", tvm.ir.save_json(host)), ("device", tvm.ir.save_json(device)))
    config["target"] = _plain(_target_without_host(actual_target).export())
    config["target_host"] = _plain(actual_host.export())
    return CapturedKernelIR(prim_func, normalized, host_func, device_func, launches[0],
                            canonical_json(config), artifacts, tuple(passes),
                            (("lowering", lowered-start), ("capture_normalization", time.perf_counter()-lowered)),
                            tuple((name, tvm.ir.save_json(func)) for name, func in
                                  (("source", prim_func), ("normalized", normalized), ("host", host_func), ("device", device_func))))
