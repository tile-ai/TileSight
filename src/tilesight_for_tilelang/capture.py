"""One official TileLang lowering, observed with public APIs only.

The kernel is lowered once with ``tilelang.lower(..., enable_device_compile=False)``
(no NVCC, no GPU). A TVM pass instrument keeps the module right after
``PipelinePlanning``: tile operations are still tile operations, while the
compiler has already decided warp-specialized roles, ring buffers and pipeline
stages. The final device module supplies launch facts (threads, dynamic shared
memory) that only the complete lowering knows.

Every failure is a refusal with a code. In particular a lowering that raises
anywhere is refused: a kernel that does not compile does not run, so it has no
time to estimate.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any, Mapping, Optional, Tuple

from .errors import Refusal

PLANNED_PASS = "PipelinePlanning"
SUPPORTED_TILELANG = ("0.1.12", "0.1.14")


@dataclass(frozen=True)
class DeviceFacts:
    """Launch facts of the selected device kernel produced by the lowering."""

    symbol: str
    grid: Tuple[Any, ...]          # blockIdx.x/y/z extents; may still contain shape variables
    threads: Tuple[int, int, int]  # threadIdx.x/y/z
    dynamic_shared_bytes: Optional[int]
    mechanisms: Tuple[str, ...]    # instruction families seen in the generated source
    cluster: Optional[Tuple[int, int, int]] = None  # None means not captured, not noncluster
    cluster_launch: Optional[bool] = None  # Explicit unit clusters also select a different CUDA template.

    @property
    def thread_count(self) -> int:
        x, y, z = self.threads
        return x * y * z


@dataclass(frozen=True)
class Capture:
    planned: Any                   # tirx.PrimFunc after PipelinePlanning (translation input)
    device: DeviceFacts
    target_arch: str
    pass_configs: Tuple[Tuple[str, Any], ...]
    compiler: Tuple[Tuple[str, str], ...]
    passes: Tuple[str, ...] = field(repr=False, default=())
    planned_sha256: str = ""
    kernel_source: str = field(repr=False, default="")
    shared_layout_facts: tuple = field(repr=False, compare=False, default=())
    shared_read_layouts: tuple = field(repr=False, compare=False, default=())
    global_read_engines: tuple = field(repr=False, compare=False, default=())
    selection: Mapping[str, Any] = field(default_factory=dict)


@lru_cache(maxsize=1)
def compiler_identity() -> Tuple[Tuple[str, str], ...]:
    """TileLang version plus a fingerprint of the installed pipeline sources and libraries."""

    import tilelang
    root = Path(tilelang.__file__).resolve().parent
    digest = hashlib.sha256()
    for path in sorted(list(root.rglob("*.py")) + list(root.rglob("*.so"))):
        digest.update(path.relative_to(root).as_posix().encode())
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    return (("tilelang_version", str(tilelang.__version__)), ("tilelang_fingerprint", digest.hexdigest()))


def _check_version() -> None:
    import tilelang
    version = str(getattr(tilelang, "__version__", ""))
    if not any(version.startswith(v) for v in SUPPORTED_TILELANG):
        raise Refusal("TILELANG_VERSION_UNSUPPORTED",
                      "TileLang %s is not supported; supported versions: %s" % (version, ", ".join(SUPPORTED_TILELANG)))


def _target(arch: str) -> Any:
    from tilelang import tvm
    return tvm.target.Target({"kind": "cuda", "arch": arch})


_MECHANISMS = (
    ("tma", re.compile(r"tma_load|tma_store|cp\.async\.bulk")),
    ("cp_async", re.compile(r"cp_async|cp\.async\.(ca|cg)")),
    ("wgmma", re.compile(r"wgmma")),
    ("mma", re.compile(r"\bmma\.sync|tl::mma_sync|ptx_mma|gemm_ss|gemm_rs")),
    ("tcgen05", re.compile(r"tcgen05")),
)


def _device_facts(artifact: Any, symbol: Optional[str] = None) -> DeviceFacts:
    device_mod = getattr(artifact, "device_mod", None)
    if device_mod is None:
        raise Refusal("DEVICE_MODULE_MISSING", "the lowering produced no device module")
    kernels = [(gv, f) for gv, f in device_mod.functions.items()
               if f.attrs is not None and "thread_extent" in f.attrs]
    if symbol is not None:
        kernels = [(gv, f) for gv, f in kernels if str(f.attrs.get('global_symbol', gv.name_hint)) == symbol]
        if len(kernels) != 1:
            raise Refusal('DEVICE_KERNEL_NOT_FOUND', 'device kernel not unique: %r' % symbol)
    if len(kernels) != 1:
        raise Refusal("KERNEL_COUNT_UNSUPPORTED",
                      "expected exactly one device kernel, found %d" % len(kernels))
    gv, func = kernels[0]
    extent = dict(func.attrs["thread_extent"])

    def get(name: str, default: int = 1) -> Any:
        value = extent.get(name)
        if value is None:
            return default
        return int(value) if hasattr(value, "value") or isinstance(value, int) else value

    threads = tuple(get("threadIdx." + a) for a in "xyz")
    if not all(isinstance(t, int) for t in threads):
        raise Refusal("THREADS_SYMBOLIC", "thread extents are not constant: %r" % (threads,))
    dyn = func.attrs.get("dyn_shared_memory_buf")
    source = str(getattr(artifact, "kernel_source", "") or "")
    if symbol is not None:
        from .capture_selection import device_source
        source = device_source(source, symbol)
    mechanisms = tuple(name for name, pattern in _MECHANISMS if pattern.search(source))
    return DeviceFacts(
        symbol=str(func.attrs.get("global_symbol", gv.name_hint)),
        grid=tuple(get("blockIdx." + a) for a in "xyz"),
        threads=threads,  # type: ignore[arg-type]
        # TileLang's CUDA wrapper launches with smem=0 when this final-device
        # attribute is absent. It is a known launch default, not missing data.
        dynamic_shared_bytes=0 if dyn is None else int(dyn),
        mechanisms=mechanisms,
        cluster=tuple(int(n) for n in func.attrs["cluster_dims"]) if "cluster_dims" in func.attrs else (1, 1, 1),
        cluster_launch="cluster_dims" in func.attrs,
    )


def capture(prim_func: Any, *, target_arch: str, pass_configs: Optional[Mapping[str, Any]] = None,
            device_kernel: Optional[str] = None) -> Capture:
    """Lower ``prim_func`` once and keep the planned module and the device launch facts."""

    _check_version()
    import tilelang
    from tilelang import tvm

    from .entry import normalize_pass_configs
    configs = normalize_pass_configs(pass_configs)
    planned: list = []
    passes: list = []
    layout_facts: list = []
    read_layouts: list = []
    read_engines: list = []

    @tvm.ir.instrument.pass_instrument
    class _Tap:
        def run_after_pass(self, mod, info):  # noqa: N805 - TVM instrument protocol
            name = str(info.name)
            passes.append(name)
            if name.split(".")[-1] == PLANNED_PASS:
                planned.append(mod)
            if name.split(".")[-1] == 'LayoutInference':
                from .capture_layouts import shared_layout_facts
                layout_facts.extend(shared_layout_facts(mod))
                from .capture_access_layouts import shared_read_layouts
                read_layouts.extend(shared_read_layouts(mod))
            if name.split(".")[-1] == 'LowerTileOp':
                from .capture_memory_engines import global_read_engines
                read_engines.extend(global_read_engines(mod))

    target = _target(target_arch)
    try:
        with tvm.transform.PassContext(opt_level=3, config=configs, instruments=[_Tap()]), target:
            artifact = tilelang.lower(prim_func, target=target, enable_device_compile=False)
    except Refusal:
        raise
    except Exception as error:  # the kernel does not compile: refuse, never continue on a partial lowering
        last = passes[-1] if passes else "before the first pass"
        message = (str(error).strip().splitlines() or [type(error).__name__])[-1][:300]
        raise Refusal("LOWERING_FAILED", "TileLang lowering failed after %s: %s" % (last, message)) from error
    if len(planned) != 1:
        raise Refusal("CHECKPOINT_AMBIGUOUS" if planned else "CHECKPOINT_MISSING",
                      "expected one %s snapshot, saw %d" % (PLANNED_PASS, len(planned)))
    module = planned[0]
    functions = list(module.functions.values())
    if len(functions) != 1:
        raise Refusal("MODULE_UNSUPPORTED", "expected one PrimFunc in the planned module, saw %d" % len(functions))
    selected, selection = functions[0], {}
    if device_kernel is not None:
        from .capture_selection import select_planned_kernel
        kernels = [(gv, f) for gv, f in artifact.device_mod.functions.items()
                   if f.attrs is not None and 'thread_extent' in f.attrs]
        selected, selection = select_planned_kernel(selected, artifact, device_kernel, kernels)
    text = module.script() if device_kernel is None else selected.script()
    return Capture(
        planned=selected,
        device=_device_facts(artifact) if device_kernel is None else _device_facts(artifact, device_kernel),
        target_arch=target_arch,
        pass_configs=tuple(sorted((str(k), v) for k, v in configs.items())),
        compiler=compiler_identity(),
        passes=tuple(passes),
        planned_sha256=hashlib.sha256(text.encode()).hexdigest(),
        kernel_source=str(getattr(artifact, "kernel_source", "") or ""),
        shared_layout_facts=tuple(layout_facts),
        shared_read_layouts=tuple(read_layouts),
        global_read_engines=tuple(read_engines),
        selection=selection,
    )
