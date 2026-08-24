"""Translate stable KernelPlan data into the current TileSight GEMM API."""

from __future__ import annotations

from dataclasses import asdict, is_dataclass
from types import MethodType
from typing import Any

from .ir_utils import dtype_bytes
from .models import (
    CopyOp,
    Diagnostic,
    GemmModelInput,
    KernelPlan,
    MatmulOp,
    ProfileOutcome,
    ProfileStatus,
    SCHEMA_VERSION,
)
from .serialization import to_jsonable


def _ensure_hopper_pipeline_compat(arch: Any) -> Any:
    """Bridge archived Hopper profiles to the newer pipeline-wave API.

    DeepStack's H100 PCIe profile predates get_tensor_core_minimum_ptx(),
    while its H100 SXM and H200 profiles expose the same Hopper instruction
    shapes.  This shim supplies only that architectural query; it does not
    alter any calibrated throughput, bandwidth, frequency, or utilization.
    """
    if getattr(arch, "core", None) != "H100":
        return arch

    shims: list[str] = []

    def get_tensor_core_minimum_ptx(_self: Any, bytes: float = 2) -> tuple[int, int, int]:
        shapes = {
            4: (8, 8, 8),
            2: (8, 8, 16),
            1: (8, 8, 32),
            0.5: (8, 8, 64),
        }
        try:
            return shapes[bytes]
        except KeyError as error:
            raise ValueError("bytes must be 4, 2, 1, or 0.5") from error

    if not hasattr(arch, "get_tensor_core_minimum_ptx"):
        arch.get_tensor_core_minimum_ptx = MethodType(get_tensor_core_minimum_ptx, arch)
        shims.append("hopper_tensor_core_minimum_ptx")

    # The pipeline-wave implementation asserts this field even when the
    # architecture has not opted into DRAM wave quantization.  Hopper SXM and
    # H200 profiles use 8196; for the archived PCIe profile it is inert because
    # apply_dram_wave_quantization remains False.
    if not hasattr(arch, "ddr_wave_bytes"):
        arch.ddr_wave_bytes = 8196
        shims.append("hopper_ddr_wave_bytes")

    if shims:
        arch.tilesight_compat_shims = tuple(shims)
    return arch


def make_tilesight_arch(name: str, calibration: str = "microbench") -> Any:
    normalized = name.lower().replace("-", "_")
    if normalized in {"a100", "a100_40g"}:
        from tilesight.arch import A100

        arch = A100()
    elif normalized in {"h200", "h200_sxm", "h200_nvl"}:
        from tilesight.arch import H200_SXM

        arch = H200_SXM()
    elif normalized == "h100_pcie":
        from tilesight.arch import H100_PCIE

        arch = H100_PCIE()
    elif normalized == "h100_sxm":
        from tilesight.arch import H100_SXM

        arch = H100_SXM()
    elif normalized == "h100":
        from tilesight.arch import H100

        arch = H100()
    else:
        raise ValueError(f"Unsupported TileSight architecture profile: {name}")

    method = getattr(arch, f"set_to_{calibration}", None)
    if method is None:
        raise ValueError(f"Architecture {name} has no {calibration!r} calibration")
    result = method()
    return _ensure_hopper_pipeline_compat(result if result is not None else arch)


def _trace_copy_roots(plan: KernelPlan, matmul: MatmulOp) -> tuple[str, str, str]:
    copies = [item for item in plan.operations if isinstance(item, CopyOp)]
    reverse = {item.destination.buffer_id: item.source.buffer_id for item in copies}
    forward = {item.source.buffer_id: item.destination.buffer_id for item in copies}

    def trace(mapping: dict[str, str], start: str) -> str:
        current = start
        seen: set[str] = set()
        while current in mapping and current not in seen:
            seen.add(current)
            current = mapping[current]
        return current

    return (
        trace(reverse, matmul.lhs.buffer_id),
        trace(reverse, matmul.rhs.buffer_id),
        trace(forward, matmul.accumulator.buffer_id),
    )


def build_gemm_model_input(plan: KernelPlan) -> GemmModelInput:
    matmuls = [item for item in plan.operations if isinstance(item, MatmulOp)]
    if len(matmuls) != 1:
        raise ValueError(f"Expected one MatmulOp, found {len(matmuls)}")
    matmul = matmuls[0]
    required = (
        matmul.m,
        matmul.n,
        matmul.k,
        matmul.tile_m,
        matmul.tile_n,
        matmul.tile_k,
        matmul.warp_m,
        matmul.warp_n,
        matmul.warp_k,
    )
    if any(value <= 0 for value in required):
        raise ValueError(f"Unresolved non-positive GEMM model field: {required}")

    lhs_root, rhs_root, out_root = _trace_copy_roots(plan, matmul)
    buffer_map = {item.id: item for item in plan.buffers}
    for buffer_id in (lhs_root, rhs_root, out_root):
        if buffer_id not in buffer_map:
            raise ValueError(f"Missing buffer {buffer_id!r} while building mem_levels")
    mem_levels = {
        "in1": [1, 1, 1, dtype_bytes(buffer_map[lhs_root].dtype)],
        "in2": [1, 1, 1, dtype_bytes(buffer_map[rhs_root].dtype)],
        "out1": [1, 1, 1, dtype_bytes(buffer_map[out_root].dtype)],
    }

    row_panel = 1
    raster_axis = "legacy"
    swizzle = plan.schedule_attributes.get("threadblock_swizzle")
    if isinstance(swizzle, dict) and swizzle.get("pattern") == "rasterization2DRow":
        panel_size = swizzle.get("panel_size")
        if isinstance(panel_size, int) and panel_size > 0:
            row_panel = panel_size

    return GemmModelInput(
        op_shape=(matmul.m, matmul.n, matmul.k),
        tb_shape=(matmul.tile_m, matmul.tile_n, matmul.tile_k),
        wp_shape=(matmul.warp_m, matmul.warp_n, matmul.warp_k),
        stage_num=matmul.stage_num,
        mem_levels=mem_levels,
        mma_type=matmul.mma_type,
        row_panel=row_panel,
        raster_axis=raster_axis,
    )


def profile_gemm_plan(
    plan: KernelPlan,
    *,
    arch: Any,
    arch_profile_name: str,
    strict: bool = True,
) -> ProfileOutcome:
    diagnostics = list(plan.diagnostics)
    provenance = {
        "tilelang": to_jsonable(plan.provenance),
        "tilesight_release": "tilesight-release-2026-07",
        "tilesight_arch_profile": arch_profile_name,
    }
    if strict and not plan.coverage.semantic_complete:
        diagnostics.append(
            Diagnostic(
                code="INCOMPLETE_PLAN",
                severity="error",
                message="Strict profiling rejected an incomplete KernelPlan",
            )
        )
        return ProfileOutcome(
            schema_version=SCHEMA_VERSION,
            status=ProfileStatus.UNSUPPORTED,
            kernel_id=plan.kernel_id,
            model_id=None,
            model_input=None,
            metrics=None,
            coverage=plan.coverage,
            diagnostics=tuple(diagnostics),
            provenance=provenance,
        )

    try:
        model_input = build_gemm_model_input(plan)
        from tilesight.fused_op_pipeline_wave.matmul_pipeline_wave import (
            calculate_matmul_pipeline_wave,
        )

        result = calculate_matmul_pipeline_wave(
            model_input.op_shape,
            model_input.tb_shape,
            model_input.wp_shape,
            model_input.stage_num,
            arch,
            model_input.mem_levels,
            row_panel=model_input.row_panel,
            batch=model_input.batch,
            mma_type=model_input.mma_type,
            column_panel=model_input.column_panel,
            raster_axis=model_input.raster_axis,
        )
        metrics = to_jsonable(asdict(result) if is_dataclass(result) else result)
        return ProfileOutcome(
            schema_version=SCHEMA_VERSION,
            status=(
                ProfileStatus.COMPLETE
                if plan.coverage.semantic_complete
                else ProfileStatus.PARTIAL
            ),
            kernel_id=plan.kernel_id,
            model_id="tilesight.calculate_matmul_pipeline_wave",
            model_input=to_jsonable(model_input),
            metrics=metrics,
            coverage=plan.coverage,
            diagnostics=tuple(diagnostics),
            provenance=provenance,
        )
    except (ImportError, ValueError, TypeError, AssertionError) as error:
        diagnostics.append(
            Diagnostic(
                code="TILESIGHT_GEMM_PROFILE_FAILED",
                severity="error",
                message=str(error),
                details={"exception_type": type(error).__name__},
            )
        )
        return ProfileOutcome(
            schema_version=SCHEMA_VERSION,
            status=ProfileStatus.UNSUPPORTED,
            kernel_id=plan.kernel_id,
            model_id="tilesight.calculate_matmul_pipeline_wave",
            model_input=None,
            metrics=None,
            coverage=plan.coverage,
            diagnostics=tuple(diagnostics),
            provenance=provenance,
        )
