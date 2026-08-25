"""Public orchestration API."""

from __future__ import annotations

from typing import Any

from .census import census_snapshot
from .gemm_schedule import build_gemm_analysis_bundle
from .ir_utils import structural_hash
from .models import (
    AdapterProfileReport,
    FactSource,
    IRSnapshot,
    OccupancyEstimate,
    PhysicalLaunchFacts,
    Provenance,
)
from .physical_extractor import (
    PhysicalArchLimits,
    estimate_residency_from_physical_facts,
    extract_cuda_physical_facts,
)
from .primitive_graph import (
    PrimitiveGraphOptions,
    build_primitive_analysis_bundle,
    infer_primitive_graph_options,
)
from .tilelang_decoder import decode_kernel_plan


def _as_primfunc(value: Any) -> Any:
    if type(value).__name__ == "PrimFunc":
        return value
    functions = getattr(value, "functions", None)
    if functions is not None:
        primfuncs = [item for item in functions.values() if type(item).__name__ == "PrimFunc"]
        if len(primfuncs) == 1:
            return primfuncs[0]
        if len(primfuncs) != 1:
            raise ValueError(f"Expected one PrimFunc in IRModule, found {len(primfuncs)}")
    raise TypeError(f"Expected a TIRX PrimFunc or single-function IRModule, got {type(value)!r}")


def analyze_primfunc(
    prim_func: Any,
    *,
    kernel_id: str,
    target_arch: str,
    specialization: dict[str, Any] | None = None,
    source_ref: str | None = None,
    tilelang_commit: str | None = None,
) -> tuple[Any, Any, Any]:
    import tilelang

    prim_func = _as_primfunc(prim_func)
    script = prim_func.script()
    provenance = Provenance(
        tilelang_version=str(getattr(tilelang, "__version__", "unknown")),
        tilelang_commit=tilelang_commit,
        target_arch=target_arch,
        checkpoint="semantic_tir",
        specialization=dict(specialization or {}),
        structural_hash=structural_hash(prim_func, script),
        source_ref=source_ref,
    )
    snapshot = IRSnapshot(
        prim_func=prim_func,
        entry_name=str(prim_func.attrs.get("global_symbol", "main")),
        provenance=provenance,
        script=script,
    )
    census = census_snapshot(snapshot)
    plan = decode_kernel_plan(snapshot, census, kernel_id=kernel_id)
    return snapshot, census, plan


def analyze_gemm_primfunc(
    prim_func: Any,
    *,
    kernel_id: str,
    target_arch: str,
    specialization: dict[str, Any] | None = None,
    source_ref: str | None = None,
    tilelang_commit: str | None = None,
    generated_device_source: str | None = None,
    physical_grid: tuple[int | str, ...] | None = None,
    dynamic_smem_bytes: int | None = None,
    static_smem_bytes: int | None = None,
    physical_arch_limits: PhysicalArchLimits | None = None,
    compiled_resident_ctas_per_sm: int | None = None,
) -> tuple[Any, Any, Any]:
    """Decode semantic TIR and optionally enrich it with compiled CUDA facts.

    The returned ``AnalysisPlanBundle`` is adapter-owned.  It contains no
    TileSight frontend objects and therefore remains inspectable and
    serializable before model binding.
    """

    snapshot, census, semantic = analyze_primfunc(
        prim_func,
        kernel_id=kernel_id,
        target_arch=target_arch,
        specialization=specialization,
        source_ref=source_ref,
        tilelang_commit=tilelang_commit,
    )
    physical: PhysicalLaunchFacts | None = None
    occupancy: OccupancyEstimate | None = None
    if generated_device_source is not None:
        physical = extract_cuda_physical_facts(
            generated_device_source,
            physical_grid=physical_grid,
            dynamic_smem_bytes=dynamic_smem_bytes,
            static_smem_bytes=static_smem_bytes,
        )
    if compiled_resident_ctas_per_sm is not None:
        if compiled_resident_ctas_per_sm <= 0:
            raise ValueError("compiled residency must be positive")
        occupancy = OccupancyEstimate(
            resident_ctas_per_sm=compiled_resident_ctas_per_sm,
            limiting_resources=("compiled_function_query",),
            resource_limits={"compiled_function_query": compiled_resident_ctas_per_sm},
            source=FactSource(
                kind="runtime_query",
                extractor_id="compiled_function_occupancy_query",
                checkpoint="compiled_function",
                confidence="exact",
                extractor_version="1",
            ),
        )
    elif physical is not None and physical_arch_limits is not None:
        occupancy = estimate_residency_from_physical_facts(
            physical,
            physical_arch_limits,
        )
    bundle = build_gemm_analysis_bundle(
        semantic,
        physical=physical,
        occupancy=occupancy,
    )
    return snapshot, census, bundle


def analyze_tilelang_kernel(
    prim_func: Any,
    *,
    kernel_id: str,
    target_arch: str,
    specialization: dict[str, Any] | None = None,
    source_ref: str | None = None,
    tilelang_commit: str | None = None,
    graph_options: PrimitiveGraphOptions | None = None,
    generated_device_source: str | None = None,
    physical_grid: tuple[int | str, ...] | None = None,
    dynamic_smem_bytes: int | None = None,
    static_smem_bytes: int | None = None,
    physical_arch_limits: PhysicalArchLimits | None = None,
    compiled_resident_ctas_per_sm: int | None = None,
) -> tuple[Any, Any, Any]:
    """Build a family-independent v1 analysis bundle from one concrete kernel."""

    snapshot, census, semantic = analyze_primfunc(
        prim_func,
        kernel_id=kernel_id,
        target_arch=target_arch,
        specialization=specialization,
        source_ref=source_ref,
        tilelang_commit=tilelang_commit,
    )
    physical = None
    if generated_device_source is not None:
        physical = extract_cuda_physical_facts(
            generated_device_source,
            physical_grid=physical_grid,
            dynamic_smem_bytes=dynamic_smem_bytes,
            static_smem_bytes=static_smem_bytes,
        )
    occupancy = None
    if compiled_resident_ctas_per_sm is not None:
        if compiled_resident_ctas_per_sm <= 0:
            raise ValueError("compiled residency must be positive")
        occupancy = OccupancyEstimate(
            resident_ctas_per_sm=compiled_resident_ctas_per_sm,
            limiting_resources=("compiled_function_query",),
            resource_limits={"compiled_function_query": compiled_resident_ctas_per_sm},
            source=FactSource(
                kind="runtime_query",
                extractor_id="compiled_function_occupancy_query",
                checkpoint="compiled_function",
                confidence="exact",
                extractor_version="1",
            ),
        )
    elif physical is not None and physical_arch_limits is not None:
        occupancy = estimate_residency_from_physical_facts(physical, physical_arch_limits)
    if graph_options is None:
        graph_options = infer_primitive_graph_options(semantic)
    bundle = build_primitive_analysis_bundle(
        semantic,
        graph_options,
        physical=physical,
        occupancy=occupancy,
    )
    return snapshot, census, bundle


def model_gemm_analysis_bundle(
    bundle: Any,
    *,
    arch: Any,
    general_gemm_options: Any | None = None,
    native_options: Any | None = None,
    tma_stream_calibration: Any | None = None,
    wgmma_workload_calibration: Any | None = None,
) -> tuple[Any, Any]:
    """Bind GEMM costs and evaluate a GEMM analysis bundle."""

    from tilesight.tilesight_new_api import NativeModelOptions, model_native

    from .plan_validation import validate_analysis_plan
    from .tilesight_new_api_bridge import bind_general_gemm_analysis_plan

    validation = validate_analysis_plan(bundle)
    if not validation.valid:
        raise ValueError(f"invalid analysis plan: {validation.diagnostics}")
    program, _op, oracle = bind_general_gemm_analysis_plan(
        bundle,
        arch=arch,
        options=general_gemm_options,
        tma_stream_calibration=tma_stream_calibration,
        wgmma_workload_calibration=wgmma_workload_calibration,
    )
    if native_options is None:
        native_options = NativeModelOptions(
            launch_name=bundle.schedule.launch_name,
            ii_mode="periodic_best",
            resident_ctas_per_sm=(
                bundle.occupancy.resident_ctas_per_sm
                if bundle.occupancy is not None
                else None
            ),
        )
    result = model_native(
        program.kernel_ir,
        program.region_ir,
        arch,
        native_options,
        oracle=oracle,
    )
    return program, result


def model_primitive_analysis_bundle(
    bundle: Any,
    *,
    arch: Any,
    cost_oracle: Any,
    options: Any | None = None,
) -> tuple[Any, Any]:
    """Evaluate a family-independent primitive DAG with TileSight new API."""

    from .plan_validation import validate_analysis_plan
    from .tilesight_new_api_bridge import model_analysis_plan_native

    validation = validate_analysis_plan(bundle)
    if not validation.valid:
        raise ValueError(f"invalid analysis plan: {validation.diagnostics}")
    return model_analysis_plan_native(
        bundle,
        arch=arch,
        cost_oracle=cost_oracle,
        options=options,
    )


def profile_tilelang_kernel(
    prim_func: Any,
    *,
    kernel_id: str,
    target_arch: str,
    arch: Any,
    cost_oracle: Any | None = None,
    graph_options: PrimitiveGraphOptions | None = None,
    native_options: Any | None = None,
    specialization: dict[str, Any] | None = None,
    source_ref: str | None = None,
    tilelang_commit: str | None = None,
    generated_device_source: str | None = None,
    physical_grid: tuple[int | str, ...] | None = None,
    dynamic_smem_bytes: int | None = None,
    static_smem_bytes: int | None = None,
    physical_arch_limits: PhysicalArchLimits | None = None,
    compiled_resident_ctas_per_sm: int | None = None,
) -> AdapterProfileReport:
    """One public path from a concrete TileLang kernel to a structured outcome."""

    _snapshot, census, bundle = analyze_tilelang_kernel(
        prim_func,
        kernel_id=kernel_id,
        target_arch=target_arch,
        specialization=specialization,
        source_ref=source_ref,
        tilelang_commit=tilelang_commit,
        graph_options=graph_options,
        generated_device_source=generated_device_source,
        physical_grid=physical_grid,
        dynamic_smem_bytes=dynamic_smem_bytes,
        static_smem_bytes=static_smem_bytes,
        physical_arch_limits=physical_arch_limits,
        compiled_resident_ctas_per_sm=compiled_resident_ctas_per_sm,
    )
    if cost_oracle is None:
        from .calibration import profile_from_tilesight_arch
        from .costs import ModelFeasibleBoundPlanCostOracle

        cost_oracle = ModelFeasibleBoundPlanCostOracle(
            profile_from_tilesight_arch(arch, architecture=target_arch)
        )
    from .outcome import profile_analysis_bundle

    program, outcome = profile_analysis_bundle(
        bundle,
        arch=arch,
        cost_oracle=cost_oracle,
        native_options=native_options,
    )
    lowering_summary = (
        {}
        if program is None
        else {
            **program.input_summary,
            "phase_to_semantic_op_ids": program.phase_to_semantic_op_ids,
            "semantic_op_to_phase_ids": program.semantic_op_to_phase_ids,
        }
    )
    return AdapterProfileReport(census, bundle, outcome, lowering_summary)
