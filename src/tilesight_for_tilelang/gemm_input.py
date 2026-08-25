"""General-GEMM cost-adapter inputs derived from a semantic KernelPlan."""

from __future__ import annotations

from .ir_utils import dtype_bytes
from .models import CopyOp, GemmModelInput, KernelPlan, MatmulOp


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
    """Build the input tuple required by TileSight's general-GEMM oracle."""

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
        raster_axis="legacy",
    )
