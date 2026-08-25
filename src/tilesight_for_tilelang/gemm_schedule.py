"""Thin GEMM view over the family-independent primitive graph builder."""

from __future__ import annotations

from math import ceil

from .models import (
    AnalysisPlanBundle,
    CopyOp,
    KernelPlan,
    MatmulOp,
    OccupancyEstimate,
    PLAN_BUNDLE_SCHEMA_VERSION,
    PhysicalLaunchFacts,
    SchedulePlan,
)
from .primitive_graph import PrimitiveGraphOptions, build_primitive_schedule_plan


def _single_matmul(plan: KernelPlan) -> MatmulOp:
    values = [item for item in plan.operations if isinstance(item, MatmulOp)]
    if len(values) != 1:
        raise ValueError(f"GEMM schedule needs exactly one MatmulOp, found {len(values)}")
    return values[0]


def _mainloop_id(plan: KernelPlan, matmul: MatmulOp) -> str:
    candidates = [
        loop
        for loop in plan.loops
        if loop.id in matmul.loop_ids and "num_stages" in loop.annotations
    ]
    if len(candidates) == 1:
        return candidates[0].id
    expected_iterations = ceil(matmul.k / matmul.tile_k)
    candidates = [
        loop
        for loop in plan.loops
        if loop.id in matmul.loop_ids
        and loop.kind == "serial"
        and loop.extent == expected_iterations
    ]
    if len(candidates) != 1:
        raise ValueError("could not identify one GEMM periodic K loop")
    return candidates[0].id


def _copy_to(copies: tuple[CopyOp, ...], buffer_id: str) -> CopyOp:
    values = [item for item in copies if item.destination.buffer_id == buffer_id]
    if len(values) != 1:
        raise ValueError(
            f"expected one mainloop copy into {buffer_id!r}, found {len(values)}"
        )
    return values[0]


def build_gemm_schedule_plan(
    plan: KernelPlan,
    *,
    fix_source_resource_order: bool = False,
) -> SchedulePlan:
    """Supply GEMM aliases and shapes; generic code owns graph topology."""

    matmul = _single_matmul(plan)
    loop_id = _mainloop_id(plan, matmul)
    loop = next(item for item in plan.loops if item.id == loop_id)
    copies = tuple(
        item
        for item in plan.operations
        if isinstance(item, CopyOp) and loop_id in item.loop_ids
    )
    load_a = _copy_to(copies, matmul.lhs.buffer_id)
    load_b = _copy_to(copies, matmul.rhs.buffer_id)
    stages = int(loop.annotations.get("num_stages", matmul.stage_num))
    async_copy_engine = (
        "tma" if matmul.mma_type in ("wgmma", "utcmma_cta1") else "cp_async"
    )
    phase_aliases = {
        load_a.id: "load_A",
        load_b.id: "load_B",
        matmul.id: "mma",
        **{
            item.id: f"boundary_{item.id}"
            for item in plan.operations
            if loop_id not in item.loop_ids
        },
    }
    return build_primitive_schedule_plan(
        plan,
        PrimitiveGraphOptions(
            periodic_loop_id=loop_id,
            periodic_graph_id="ko",
            iterations=ceil(matmul.k / matmul.tile_k),
            stages=stages,
            work_grid=(
                ceil(matmul.m / matmul.tile_m),
                ceil(matmul.n / matmul.tile_n),
                1,
            ),
            async_copy_engine=async_copy_engine,
            phase_aliases=phase_aliases,
            buffer_aliases={
                matmul.lhs.buffer_id: "A_tile",
                matmul.rhs.buffer_id: "B_tile",
                matmul.accumulator.buffer_id: "C_accumulator",
            },
            buffer_shape_overrides={
                matmul.lhs.buffer_id: (matmul.tile_m, matmul.tile_k),
                matmul.rhs.buffer_id: (matmul.tile_k, matmul.tile_n),
                matmul.accumulator.buffer_id: (matmul.tile_m, matmul.tile_n),
            },
            boundary_anchor_operation_id=matmul.id,
            fix_resource_order=fix_source_resource_order,
        ),
    )


def build_gemm_analysis_bundle(
    plan: KernelPlan,
    *,
    physical: PhysicalLaunchFacts | None = None,
    occupancy: OccupancyEstimate | None = None,
    fix_source_resource_order: bool = False,
) -> AnalysisPlanBundle:
    """Build the single-GEMM cost-binding view over the generic DAG."""

    return AnalysisPlanBundle(
        schema_version=PLAN_BUNDLE_SCHEMA_VERSION,
        semantic=plan,
        schedule=build_gemm_schedule_plan(
            plan,
            fix_source_resource_order=fix_source_resource_order,
        ),
        physical=physical,
        occupancy=occupancy,
        extensions={"analysis_path": "general_gemm_cost_binding_v1"},
    )
