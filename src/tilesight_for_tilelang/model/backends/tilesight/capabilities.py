"""Executable contract for the TileSight H200 symbols used by this adapter.

This module is intentionally not a cost model.  It validates one upstream
TileSight source checkout and records the behavior of the official functions
that later stages are allowed to call.  No CUDA compiler, device query, local
calibration pack, or generated artifact is involved.
"""

from __future__ import annotations

import hashlib
import importlib
import inspect
import json
import math
import os
import subprocess
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from types import ModuleType
from typing import Any

TILESIGHT_SOURCE_ROOT_ENV = "TILESIGHT_SOURCE_ROOT"
EXPECTED_TILESIGHT_REVISION = "7dd2179f0e8f89039cd1296b184750cde759fa5d"
CAPABILITY_SCHEMA_VERSION = "tilesight-h200-capability-ledger/v1"


class TileSightCapabilityError(RuntimeError):
    """The configured TileSight checkout does not satisfy the frozen contract."""


@dataclass(frozen=True)
class OfficialSymbol:
    """One upstream callable and the exact source-scoped contract we consume."""

    symbol_id: str
    module: str
    qualname: str
    signature: str
    output_scope: str
    completion_semantics: str
    packaging_scope: str = "source_checkout"


@dataclass(frozen=True)
class LoadedTileSight:
    """Validated upstream checkout plus imported modules under that checkout."""

    source_root: Path
    revision: str
    modules: dict[str, ModuleType]


_MODULES = (
    "tilesight.arch.h200_sxm",
    "tilesight.fused_op_pipeline_wave.overlap_analysis",
    "tilesight.fused_op_pipeline_wave.periodic_schedule",
    "tilesight.tilesight_new_api.frontend",
    "tilesight.tilesight_new_api.ir",
    "tilesight.tilesight_new_api.regions",
    "tilesight.tilesight_new_api.native_executor",
    "tilesight.tilesight_new_api.ops.registry",
    "tilesight.tilesight_new_api.ops.schema",
    "tilesight.tilesight_new_api.ops.throughput",
    "tilesight.tilesight_new_api.cache.api",
    "tilesight.tilesight_new_api.cache.ir",
    "tilesight.tilesight_new_api.adapters.general_gemm",
    "case_study.flash_atten.fa3_model",
)


def _git(source_root: Path, *args: str) -> str:
    completed = subprocess.run(
        ("git", "-C", str(source_root), *args),
        check=False,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    if completed.returncode:
        detail = completed.stderr.strip() or completed.stdout.strip()
        raise TileSightCapabilityError(f"cannot inspect TileSight checkout: {detail}")
    return completed.stdout.strip()


def _under(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
    except ValueError:
        return False
    return True


def _reject_foreign_imports(source_root: Path) -> None:
    for name, module in tuple(sys.modules.items()):
        if name != "tilesight" and not name.startswith(("tilesight.", "case_study")):
            continue
        module_file = getattr(module, "__file__", None)
        if module_file is None:
            continue
        if not _under(Path(module_file).resolve(), source_root):
            raise TileSightCapabilityError(
                f"module {name!r} was already imported outside TILESIGHT_SOURCE_ROOT: "
                f"{module_file}"
            )


def load_official_tilesight(
    source_root: str | os.PathLike[str] | None = None,
    *,
    expected_revision: str = EXPECTED_TILESIGHT_REVISION,
) -> LoadedTileSight:
    """Validate and import the exact source checkout used by the bridge."""

    configured = source_root or os.environ.get(TILESIGHT_SOURCE_ROOT_ENV)
    if not configured:
        raise TileSightCapabilityError(
            f"set {TILESIGHT_SOURCE_ROOT_ENV} to an absolute TileSight source checkout"
        )
    root = Path(configured).expanduser()
    if not root.is_absolute():
        raise TileSightCapabilityError(f"{TILESIGHT_SOURCE_ROOT_ENV} must be absolute")
    root = root.resolve()
    if not (root / "tilesight").is_dir() or not (root / "case_study").is_dir():
        raise TileSightCapabilityError(
            "TileSight source root must contain both tilesight/ and case_study/"
        )
    revision = _git(root, "rev-parse", "HEAD")
    if revision != expected_revision:
        raise TileSightCapabilityError(
            f"TileSight revision mismatch: expected {expected_revision}, got {revision}"
        )
    dirty = _git(root, "status", "--porcelain", "--untracked-files=normal")
    if dirty:
        raise TileSightCapabilityError("TileSight source checkout must be clean")

    _reject_foreign_imports(root)
    root_text = str(root)
    if root_text not in sys.path:
        sys.path.insert(0, root_text)
    modules = {name: importlib.import_module(name) for name in _MODULES}
    for name, module in modules.items():
        module_file = getattr(module, "__file__", None)
        if module_file is None or not _under(Path(module_file).resolve(), root):
            raise TileSightCapabilityError(
                f"upstream module {name!r} was not imported from the configured checkout"
            )
    return LoadedTileSight(root, revision, modules)


def _symbol(
    loaded: LoadedTileSight,
    module: str,
    qualname: str,
    *,
    symbol_id: str,
    output_scope: str,
    completion_semantics: str,
) -> tuple[OfficialSymbol, Any]:
    value: Any = loaded.modules[module]
    for part in qualname.split("."):
        value = getattr(value, part)
    return (
        OfficialSymbol(
            symbol_id=symbol_id,
            module=module,
            qualname=qualname,
            signature=str(inspect.signature(value)),
            output_scope=output_scope,
            completion_semantics=completion_semantics,
        ),
        value,
    )


def _float(value: Any) -> float:
    result = float(value)
    if not math.isfinite(result):
        raise TileSightCapabilityError(
            f"official TileSight returned non-finite value {value!r}"
        )
    return result


def _probe_persistent_rejection(loaded: LoadedTileSight, arch: Any) -> dict[str, str]:
    frontend = loaded.modules["tilesight.tilesight_new_api.frontend"]
    ir_module = loaded.modules["tilesight.tilesight_new_api.ir"]
    regions = loaded.modules["tilesight.tilesight_new_api.regions"]
    native = loaded.modules["tilesight.tilesight_new_api.native_executor"]

    kernel = frontend.Kernel("persistent_probe")
    launch = kernel.launch(work_grid=(8,), physical_grid=(4,), threads=128)
    loop = launch.periodic("body", iterations=1)
    actor = loop.actor("consumer")
    phase = actor.compute(
        "compute",
        flops=1,
        engine="cuda",
        timing=ir_module.Timing(
            1e-9,
            (ir_module.ResourceTiming("cuda", 1e-9),),
        ),
    )
    actor.sequence(phase.at(0))
    region = regions.LoopRegion(
        "root",
        trip_count=1,
        body=regions.PhaseRegion(phase),
    )
    try:
        native.model_native(kernel.build(), region, arch)
    except native.NativeModelError as error:
        return {"exception": type(error).__name__, "message": str(error)}
    raise TileSightCapabilityError(
        "model_native unexpectedly accepted a persistent launch"
    )


def _probe_cache(loaded: LoadedTileSight, arch: Any) -> dict[str, Any]:
    cache_ir = loaded.modules["tilesight.tilesight_new_api.cache.ir"]
    model_cache = loaded.modules["tilesight.tilesight_new_api.cache.api"].model_cache
    tile_bytes = 16 * 16 * 2
    region = cache_ir.TensorTileRegion(
        "A",
        cache_ir.Projection((0,)),
        (16, 16),
        2,
    )
    problem = cache_ir.CacheProblem(
        grid=cache_ir.TileGrid((2, 2), ("m", "n")),
        accesses=(cache_ir.CacheAccessIR.load("load_A", region),),
        traversal=cache_ir.RowMajorTraversal(132, 132),
        l2=cache_ir.CacheLevelConfig("l2", arch.l2_capacity, tile_bytes),
        l1_5=cache_ir.CacheLevelConfig(
            "l1_5",
            arch.l1_5_capacity_per_group,
            tile_bytes,
            associativity=arch.l1_5_associativity,
            cacheline_bytes=arch.l1_5_cacheline_bytes,
        ),
        l1_5_group_size=arch.l1_5_group_size,
    )
    result = model_cache(problem)
    return {
        "backend": result.backend,
        "problem_digest": result.problem_digest,
        "aggregate": asdict(result.aggregate),
        "traffic": asdict(result.traffic),
    }


def build_capability_ledger(
    source_root: str | os.PathLike[str] | None = None,
) -> dict[str, Any]:
    """Execute all upstream probes and return a deterministic capability payload."""

    loaded = load_official_tilesight(source_root)
    arch_type = loaded.modules["tilesight.arch.h200_sxm"].H200_SXM
    arch = arch_type().set_to_microbench()
    overlap = loaded.modules["tilesight.fused_op_pipeline_wave.overlap_analysis"]
    registry = loaded.modules["tilesight.tilesight_new_api.ops.registry"]
    throughput = loaded.modules["tilesight.tilesight_new_api.ops.throughput"]

    symbols_and_values = (
        _symbol(
            loaded,
            "tilesight.tilesight_new_api.ops.throughput",
            "bind_work_throughputs",
            symbol_id="tilesight.work_throughput_binding.v1",
            output_scope="whole_device",
            completion_semantics="service_only",
        ),
        _symbol(
            loaded,
            "tilesight.fused_op_pipeline_wave.overlap_analysis",
            "hw_usage_from_resources",
            symbol_id="tilesight.per_sm_resource_usage.v1",
            output_scope="per_sm",
            completion_semantics="independent_resource_service",
        ),
        _symbol(
            loaded,
            "tilesight.fused_op_pipeline_wave.overlap_analysis",
            "make_op_group",
            symbol_id="tilesight.per_sm_op_group.v1",
            output_scope="per_sm",
            completion_semantics="full_resource_overlap_max",
        ),
        _symbol(
            loaded,
            "tilesight.tilesight_new_api.cache.api",
            "model_cache",
            symbol_id="tilesight.cache_reuse_distance.v1",
            output_scope="whole_logical_grid",
            completion_semantics="cache_facts_and_traffic_only",
        ),
        _symbol(
            loaded,
            "tilesight.tilesight_new_api.native_executor",
            "model_native",
            symbol_id="tilesight.native_finite_launch.v1",
            output_scope="whole_grid",
            completion_semantics="finite_kernel_body_and_launch",
        ),
        _symbol(
            loaded,
            "tilesight.tilesight_new_api.adapters.general_gemm",
            "model_general_gemm",
            symbol_id="tilesight.general_gemm.v1",
            output_scope="periodic_and_whole_grid",
            completion_semantics="profile_dependent",
        ),
        _symbol(
            loaded,
            "case_study.flash_atten.fa3_model",
            "model_fa3_us",
            symbol_id="tilesight.fa3_source_model.v1",
            output_scope="whole_grid",
            completion_semantics="kernel_body_plus_fixed_launch",
        ),
    )

    gemm = registry.make_gemm(
        m=128,
        n=128,
        k=64,
        a_storage_dtype="fp16",
        b_storage_dtype="fp16",
        result_storage_dtype="fp16",
        compute_dtype="fp16",
        accumulation_dtype="fp32",
    )
    bindings = throughput.bind_work_throughputs(gemm, arch)
    tensor_work = bindings[0]
    tensor_flops = tensor_work.work.issue_equivalent_flops
    per_sm_group = overlap.make_op_group(
        "gemm_probe",
        arch,
        tensor_flops=tensor_flops,
    )
    scale = per_sm_group.usage.tensor_time / tensor_work.service_time_s

    requests = {
        name: throughput.resolve_throughput(
            arch,
            throughput.ThroughputRequest(engine, dtype, op_class),
            fallback,
        )
        for name, engine, dtype, op_class, fallback in (
            ("cuda_fp32", "cuda", "fp32", "add", None),
            ("cuda_fp16", "cuda", "fp16", "add", None),
            ("tensor_fp16", "tensor", "fp16", "mma", None),
            ("tensor_bf16", "tensor", "bf16", "mma", None),
            (
                "sfu_fp32_exp",
                "sfu",
                "fp32",
                "exp",
                throughput.ThroughputFallbackPolicy(allow_dtype_agnostic_sfu=True),
            ),
        )
    }

    multi = overlap.make_op_group(
        "multi_resource_probe",
        arch,
        ddr_io=1,
        l2_io=1,
        l1_5_io=1e9,
        smem_io=1,
        tensor_flops=1,
        cuda_flops=1,
        sfu_flops=1,
    )
    usage = multi.usage
    general_options = loaded.modules[
        "tilesight.tilesight_new_api.adapters.general_gemm"
    ].GeneralGemmOptions()

    return {
        "schema_version": CAPABILITY_SCHEMA_VERSION,
        "upstream": {
            "repository": "https://github.com/Hamerlate/TileSight",
            "revision": loaded.revision,
            "source_root_env": TILESIGHT_SOURCE_ROOT_ENV,
            "requires_clean_checkout": True,
        },
        "architecture": {
            "constructor": "tilesight.arch.h200_sxm.H200_SXM().set_to_microbench()",
            "sm_count": arch.sm_count,
            "ddr_bandwidth_Bps": _float(arch.ddr_bandwidth),
            "l2_bandwidth_Bps": _float(arch.l2_bandwidth),
            "l1_5_bandwidth_Bps": _float(arch.l1_5_bandwidth),
            "smem_bandwidth_Bps": _float(arch.smem_bandwidth),
            "fp16_tensor_flops_per_s": _float(arch.fp16_tensor_flops),
            "fp32_cuda_flops_per_s": _float(arch.fp32_cuda_core_flops),
            "fp16_cuda_flops_per_s": _float(arch.fp16_cuda_core_flops),
            "sfu_ops_per_s": _float(arch.sfu_flops),
            "l2_capacity_bytes": arch.l2_capacity,
            "l1_5_capacity_per_group_bytes": arch.l1_5_capacity_per_group,
            "l1_5_group_size": arch.l1_5_group_size,
        },
        "symbols": [asdict(item) for item, _value in symbols_and_values],
        "probes": {
            "gemm_work_binding": {
                "shape": {"m": 128, "n": 128, "k": 64},
                "semantic_flops": tensor_work.work.semantic_flops,
                "issue_equivalent_flops": tensor_flops,
                "whole_device_service_s": tensor_work.service_time_s,
                "per_sm_tensor_service_s": usage_value(
                    per_sm_group.usage, "tensor_time"
                ),
                "per_sm_to_whole_device_ratio": scale,
                "expected_ratio_sm_count_over_default_max_util": arch.sm_count / 0.9,
            },
            "throughput_support": {
                name: {
                    "supported": item.supported,
                    "capacity_per_s": item.capacity_per_s,
                    "source": item.source,
                    "fallback": item.fallback,
                }
                for name, item in sorted(requests.items())
            },
            "multi_resource_completion": {
                "service_s": {
                    "ddr": usage.ddr_time,
                    "l2": usage.l2_time,
                    "l1_5": usage.l1_5_time,
                    "smem": usage.smem_time,
                    "tensor": usage.tensor_time,
                    "cuda": usage.cuda_time,
                    "sfu": usage.sfu_time,
                },
                "op_group_latency_s": multi.latency,
                "dominant_resource": "l1_5",
                "l1_5_included_in_total_full_overlap": multi.latency == usage.l1_5_time,
                "default_max_util": inspect.signature(overlap.make_op_group)
                .parameters["max_util"]
                .default,
            },
            "cache": _probe_cache(loaded, arch),
            "native_persistent_launch": _probe_persistent_rejection(loaded, arch),
            "composite_defaults": {
                "general_gemm_profile": general_options.profile,
                "fa3_available_from_source_checkout": True,
                "fa3_packaged_under_tilesight_wheel": False,
            },
        },
        "adapter_policy": {
            "phase_compute": {
                "tensor": "fp16 only in v1",
                "cuda": "fp32 only in v1",
                "sfu": "explicit TileSight dtype-agnostic fallback",
                "bf16_tensor": "unsupported until an explicit upstream alias is approved",
            },
            "periodic_owner": "generic TileSight PeriodicDAG",
            "finite_grid_owner": {
                "gemm": "TileSight general GEMM legacy_calibrated profile",
                "attention": "TileSight source-scoped FA3 model",
            },
            "forbidden_inputs": [
                "generated CUDA",
                "PTX",
                "cubin",
                "SASS",
                "nvcc/ptxas/cuobjdump metadata",
                "live device query",
                "adapter calibration packs",
            ],
        },
    }


def usage_value(usage: Any, name: str) -> float:
    """Read one official HardwareUsage field and reject invalid values."""

    return _float(getattr(usage, name))


def capability_envelope(payload: dict[str, Any]) -> dict[str, Any]:
    """Wrap a payload with a deterministic SHA-256 digest."""

    encoded = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    )
    return {
        "payload": payload,
        "payload_sha256": hashlib.sha256(encoded.encode("utf-8")).hexdigest(),
    }
