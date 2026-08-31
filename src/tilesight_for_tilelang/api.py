"""Public orchestration API."""

from __future__ import annotations

import warnings
from dataclasses import replace
from datetime import datetime, timezone
from importlib import metadata as importlib_metadata
from time import perf_counter
from typing import Any, Literal

from .census import census_snapshot
from .errors import (
    ARTIFACT_INVALID,
    EXTERNAL_COMPONENT_FAILED,
    ArtifactValidationError,
    diagnostic_from_exception,
)
from .gemm_schedule import build_gemm_analysis_bundle
from .instrumentation import StageTimer
from .ir_utils import structural_hash
from .models import (
    AdapterProfileReport,
    AnalysisProvenance,
    CalibrationSelection,
    Diagnostic,
    FactSource,
    IRSnapshot,
    OccupancyEstimate,
    PhysicalLaunchFacts,
    Provenance,
    StageResult,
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


def _package_version(module: Any, distribution_name: str) -> str:
    """Resolve source or installed-distribution version for provenance."""

    declared = getattr(module, "__version__", None)
    if declared not in (None, ""):
        return str(declared)
    try:
        return str(importlib_metadata.version(distribution_name))
    except Exception:
        return "unknown"


def _composition_cost_coverage(
    bindings: tuple[Any, ...],
    compositions: tuple[Any, ...],
) -> dict[str, Any]:
    """Summarize the costs actually presented to TileSight for every bound wave.

    The contextual oracle cannot expose final coverage before TileSight binds a
    full/tail wave context.  Its audit sink is therefore the authoritative
    post-model source for public fidelity counts.
    """

    if len(bindings) != len(compositions):
        raise ArtifactValidationError(
            "cost binding and composition audit records are not one-to-one",
            boundary="adapter.cost_resolve",
        )
    if not bindings:
        return {
            "status": "context_deferred",
            "accounting": "unique_phases_cross_wave_fidelity",
            "wave_bindings": 0,
            "unique_phase_count": 0,
            "phase_evaluations": 0,
        }
    count_names = {
        "exact_workload": "exact_count",
        "mixed_evidence": "mixed_evidence_count",
        "resource_capacity_bound": "capacity_bound_count",
        "synthetic_contract": "synthetic_contract_count",
    }
    evaluation_totals = {name: 0 for name in count_names.values()}
    evaluation_totals["unresolved_count"] = 0
    evaluation_totals["conflict_count"] = 0
    phase_fidelities: dict[str, set[str]] = {}
    by_wave = []
    for binding, composition in zip(bindings, compositions):
        wave_counts = {name: 0 for name in count_names.values()}
        wave_counts["unresolved_count"] = 0
        wave_counts["conflict_count"] = 0
        for record in composition.records:
            if record.status == "conflict":
                wave_counts["conflict_count"] += 1
                wave_counts["unresolved_count"] += 1
                phase_fidelities.setdefault(record.phase_id, set()).add("unresolved")
                continue
            if record.status == "unresolved":
                wave_counts["unresolved_count"] += 1
                phase_fidelities.setdefault(record.phase_id, set()).add("unresolved")
                continue
            name = count_names.get(record.fidelity)
            if name is None:
                wave_counts["unresolved_count"] += 1
                phase_fidelities.setdefault(record.phase_id, set()).add("unresolved")
            else:
                wave_counts[name] += 1
                phase_fidelities.setdefault(record.phase_id, set()).add(
                    record.fidelity
                )
        for name, value in wave_counts.items():
            evaluation_totals[name] += value
        by_wave.append(
            {
                "wave_kind": binding.wave.wave_kind,
                "active_ctas": binding.wave.active_ctas,
                "resident_ctas_per_sm": binding.wave.resident_ctas_per_sm,
                "phase_evaluations": len(composition.records),
                **wave_counts,
            }
        )
    totals = {name: 0 for name in count_names.values()}
    totals["unresolved_count"] = 0
    for fidelities in phase_fidelities.values():
        if "unresolved" in fidelities:
            totals["unresolved_count"] += 1
        elif "mixed_evidence" in fidelities or len(fidelities) > 1:
            totals["mixed_evidence_count"] += 1
        elif fidelities == {"exact_workload"}:
            totals["exact_count"] += 1
        elif fidelities == {"resource_capacity_bound"}:
            totals["capacity_bound_count"] += 1
        elif fidelities == {"synthetic_contract"}:
            totals["synthetic_contract_count"] += 1
        else:
            totals["unresolved_count"] += 1
    return {
        "status": "incomplete" if totals["unresolved_count"] else "resolved",
        "accounting": "unique_phases_cross_wave_fidelity",
        "wave_bindings": len(bindings),
        "unique_phase_count": len(phase_fidelities),
        "phase_evaluations": sum(len(item.records) for item in compositions),
        **totals,
        "conflict_count": evaluation_totals["conflict_count"],
        "evaluation_counts": evaluation_totals,
        "by_wave": by_wave,
    }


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


def _finalize_analysis_bundle(bundle: Any) -> Any:
    """Apply fact-only enrichment shared by every public analysis entry."""

    if bundle.physical is None:
        return bundle
    from .physical_binding import bind_schedule_phases_to_physical

    return bind_schedule_phases_to_physical(bundle)


def analyze_primfunc(
    prim_func: Any,
    *,
    kernel_id: str,
    target_arch: str,
    specialization: dict[str, Any] | None = None,
    source_ref: str | None = None,
    tilelang_commit: str | None = None,
) -> tuple[Any, Any, Any]:
    snapshot, census = _snapshot_and_census(
        prim_func,
        target_arch=target_arch,
        specialization=specialization,
        source_ref=source_ref,
        tilelang_commit=tilelang_commit,
    )
    from .legacy_projector import project_vnext_bundle_to_legacy
    from .semantic_extractor import extract_semantic_analysis_bundle

    bundle = extract_semantic_analysis_bundle(snapshot, census, kernel_id=kernel_id)
    plan = project_vnext_bundle_to_legacy(
        bundle,
        provenance=snapshot.provenance,
    )
    return snapshot, census, plan


def _snapshot_and_census(
    prim_func: Any,
    *,
    target_arch: str,
    specialization: dict[str, Any] | None = None,
    source_ref: str | None = None,
    tilelang_commit: str | None = None,
) -> tuple[Any, Any]:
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
    return snapshot, census


def analyze_semantic_primfunc_vnext(
    prim_func: Any,
    *,
    kernel_id: str,
    target_arch: str,
    specialization: dict[str, Any] | None = None,
    source_ref: str | None = None,
    tilelang_commit: str | None = None,
    extern_mode: Literal["audit", "strict"] = "audit",
) -> tuple[Any, Any, Any]:
    """Build the strict Phase-1 Semantic Fact IR bundle.

    This entry exposes the new producer while the legacy model remains behind
    its compatibility boundary.  It does not build physical or resolved facts.
    """

    from .semantic_extractor import extract_semantic_analysis_bundle

    snapshot, census = _snapshot_and_census(
        prim_func,
        target_arch=target_arch,
        specialization=specialization,
        source_ref=source_ref,
        tilelang_commit=tilelang_commit,
    )
    bundle = extract_semantic_analysis_bundle(
        snapshot,
        census,
        kernel_id=kernel_id,
        extern_mode=extern_mode,
    )
    return snapshot, census, bundle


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
    bundle = _finalize_analysis_bundle(bundle)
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
    bundle = _finalize_analysis_bundle(bundle)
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


def profile_primfunc(
    prim_func: Any,
    *,
    kernel_id: str,
    target_arch: str,
    arch: Any,
    cost_oracle: Any | None = None,
    cost_oracle_factory: Any | None = None,
    fallback_policy: str = "capacity",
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
    """Profile one already-materialized semantic PrimFunc.

    This is the lowest public API layer.  It never imports a user file and it
    never guesses a PrimFunc in a multi-function IRModule.
    """

    semantic_timer = StageTimer("semantic")
    try:
        _snapshot, census, semantic = analyze_primfunc(
            prim_func,
            kernel_id=kernel_id,
            target_arch=target_arch,
            specialization=specialization,
            source_ref=source_ref,
            tilelang_commit=tilelang_commit,
        )
    except KeyboardInterrupt:
        raise
    except Exception as exc:
        invalid_input = isinstance(exc, (TypeError, ArtifactValidationError))
        diagnostic = diagnostic_from_exception(
            exc,
            code=ARTIFACT_INVALID if invalid_input else EXTERNAL_COMPONENT_FAILED,
            boundary=getattr(exc, "boundary", "adapter.semantic_analysis"),
            message=(
                "semantic analysis input violated the PrimFunc contract"
                if invalid_input
                else "semantic TIR analysis failed"
            ),
            category="internal",
            stage="semantic",
        )
        return AdapterProfileReport(
            None,
            None,
            None,
            stages=(semantic_timer.finish("failed", diagnostics=(diagnostic,)),),
        )
    stages = [semantic_timer.finish(
        "complete",
        coverage={"semantic_ops": len(semantic.operations)},
        diagnostics=semantic.diagnostics,
        artifact_hashes={"prim_func": _snapshot.provenance.structural_hash},
    )]
    physical_timer = StageTimer("physical", requested=generated_device_source is not None)
    physical = None
    occupancy = None
    physical_diagnostics: list[Diagnostic] = []
    if generated_device_source is not None:
        try:
            physical = extract_cuda_physical_facts(
                generated_device_source,
                physical_grid=physical_grid,
                dynamic_smem_bytes=dynamic_smem_bytes,
                static_smem_bytes=static_smem_bytes,
            )
        except KeyboardInterrupt:
            raise
        except Exception as exc:
            physical_diagnostics.append(
                diagnostic_from_exception(
                    exc,
                    code=(ARTIFACT_INVALID if isinstance(exc, ValueError) else EXTERNAL_COMPONENT_FAILED),
                    boundary="adapter.physical_extract",
                    message="physical CUDA facts could not be extracted",
                    category="internal",
                    stage="physical",
                )
            )
    if compiled_resident_ctas_per_sm is not None:
        if compiled_resident_ctas_per_sm <= 0:
            physical_diagnostics.append(
                Diagnostic(
                    ARTIFACT_INVALID,
                    "error",
                    "compiled residency must be positive",
                    category="internal",
                    stage="physical",
                    boundary="cuda.occupancy_query",
                )
            )
        else:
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
        try:
            occupancy = estimate_residency_from_physical_facts(physical, physical_arch_limits)
        except KeyboardInterrupt:
            raise
        except Exception as exc:
            physical_diagnostics.append(
                diagnostic_from_exception(
                    exc,
                    code=ARTIFACT_INVALID if isinstance(exc, ValueError) else EXTERNAL_COMPONENT_FAILED,
                    boundary="adapter.occupancy_estimate",
                    message="physical occupancy could not be estimated",
                    category="internal",
                    stage="physical",
                )
            )
    if graph_options is None:
        graph_options = infer_primitive_graph_options(semantic)
    bundle = build_primitive_analysis_bundle(
        semantic,
        graph_options,
        physical=physical,
        occupancy=occupancy,
    )
    bundle = _finalize_analysis_bundle(bundle)
    if physical is not None:
        physical_diagnostics.extend(physical.diagnostics)
    physical_status = (
        "failed"
        if generated_device_source is not None and physical is None
        else "partial"
        if any(item.severity == "error" for item in physical_diagnostics)
        else "complete"
        if physical is not None
        else "skipped"
    )
    stages.append(
        physical_timer.finish(
            physical_status,
            coverage={
                "device_source_supplied": generated_device_source is not None,
                "physical_block": None if physical is None else physical.physical_block,
                "thread_groups": 0 if physical is None else len(physical.thread_groups),
                "instruction_groups": 0 if physical is None else len(physical.instruction_groups),
                "occupancy_present": occupancy is not None,
                "dynamic_smem_known": bool(physical and physical.dynamic_smem_bytes is not None),
            },
            diagnostics=tuple(physical_diagnostics),
        )
    )
    if cost_oracle is None and cost_oracle_factory is not None:
        cost_oracle = cost_oracle_factory(bundle)
    if cost_oracle is None:
        if fallback_policy == "strict":
            from .costs import StaticPlanCostOracle

            cost_oracle = StaticPlanCostOracle({})
        elif fallback_policy == "capacity":
            from .calibration import profile_from_tilesight_arch
            from .costs import ModelFeasibleBoundPlanCostOracle

            cost_oracle = ModelFeasibleBoundPlanCostOracle(
                profile_from_tilesight_arch(arch, architecture=target_arch)
            )
        else:
            raise ValueError("fallback_policy must be 'capacity' or 'strict'")
    from .outcome import profile_analysis_bundle
    from .tilesight_new_api_bridge import lower_analysis_plan

    lowering_timer = StageTimer("lowering")
    lowered_program = None
    try:
        lowered_program = lower_analysis_plan(bundle, cost_oracle)
        stages.append(
            lowering_timer.finish(
                "complete",
                coverage={"periodic_loops": len(bundle.schedule.periodic_loops) if bundle.schedule else 0},
            )
        )
    except Exception as exc:
        stages.append(
            lowering_timer.finish(
                "failed",
                diagnostics=(
                    diagnostic_from_exception(
                        exc,
                        code="LOWERING_FAILED",
                        boundary="tilesight.lower",
                        severity="error",
                        message="TileSight lowering failed",
                        category="unsupported",
                        stage="lowering",
                    ),
                ),
            )
        )
    model_timer = StageTimer("model")
    program, outcome = profile_analysis_bundle(
        bundle,
        arch=arch,
        cost_oracle=cost_oracle,
        native_options=native_options,
        lowered_program=lowered_program,
    )
    stages.append(
        model_timer.finish(
            "complete" if outcome.status == "complete" else "partial",
            coverage=dict(outcome.coverage),
            diagnostics=outcome.diagnostics,
        )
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
    return AdapterProfileReport(
        census,
        bundle,
        outcome,
        lowering_summary,
        stages=tuple(stages),
    )


def profile_tilelang_kernel(
    kernel: Any,
    *,
    prim_func_name: str | None = None,
    gpu: str | None = None,
    target: str | None = None,
    ir_only: bool = False,
    device: int | None = None,
    calibration: Any = "auto",
    fallback_policy: str = "capacity",
    cache_dir: str | None = None,
    artifact_dir: str | None = None,
    compile_options: dict[str, Any] | None = None,
    **profile_options: Any,
) -> AdapterProfileReport:
    """Profile a TileLang kernel object exposing ``get_tir`` or ``prim_func``.

    Passing a PrimFunc directly remains supported through v0.2.x but is
    deprecated; call :func:`profile_primfunc` for that layer explicitly.
    """

    from .entry import select_primfunc

    specialization = dict(profile_options.get("specialization") or {})
    if type(kernel).__name__ == "PrimFunc":
        warnings.warn(
            "profile_tilelang_kernel(PrimFunc, ...) is deprecated; use "
            "profile_primfunc(...) or the high-level profile(file=..., function=...). "
            "It will be removed in v0.3.0.",
            DeprecationWarning,
            stacklevel=2,
        )
        if gpu is None:
            return profile_primfunc(kernel, fallback_policy=fallback_policy, **profile_options)
        return _profile_with_environment(
            kernel,
            kernel_id=str(profile_options.pop("kernel_id", "kernel")),
            gpu=gpu,
            target=target,
            ir_only=ir_only,
            device=device,
            calibration=calibration,
            fallback_policy=fallback_policy,
            cache_dir=cache_dir,
            artifact_dir=artifact_dir,
            compile_options=compile_options,
            profile_options=profile_options,
        )
    if hasattr(kernel, "get_tir") and callable(kernel.get_tir):
        materialized = kernel.get_tir(**specialization)
    elif getattr(kernel, "prim_func", None) is not None:
        if specialization:
            raise ValueError("specialization cannot be applied to a materialized kernel.prim_func")
        materialized = kernel.prim_func
    else:
        materialized = kernel
    prim_func, _name, _selection = select_primfunc(materialized, prim_func_name)
    if gpu is not None:
        return _profile_with_environment(
            prim_func,
            kernel_id=str(profile_options.pop("kernel_id", _name)),
            gpu=gpu,
            target=target,
            ir_only=ir_only,
            device=device,
            calibration=calibration,
            fallback_policy=fallback_policy,
            cache_dir=cache_dir,
            artifact_dir=artifact_dir,
            compile_options=compile_options,
            profile_options=profile_options,
        )
    return profile_primfunc(prim_func, fallback_policy=fallback_policy, **profile_options)


def profile(
    *,
    file: str,
    function: str,
    factory_args: dict[str, Any] | None = None,
    specialization: dict[str, Any] | None = None,
    prim_func: str | None = None,
    gpu: str,
    target: str | None = None,
    ir_only: bool = False,
    device: int | None = None,
    calibration: Any = "auto",
    fallback_policy: str = "capacity",
    source_root: str | None = None,
    cache_dir: str | None = None,
    artifact_dir: str | None = None,
    compile_options: dict[str, Any] | None = None,
    **profile_options: Any,
) -> AdapterProfileReport:
    """Resolve ``file:function`` and profile exactly the selected PrimFunc."""

    from .entry import EntryResolutionError, resolve_kernel_entry
    from .models import KernelEntry

    started = perf_counter()
    timestamp = datetime.now(timezone.utc).isoformat()
    entry_timer = StageTimer("entry")
    request_error = None
    if not isinstance(file, str) or not file:
        request_error = "file must be a non-empty string"
    elif not isinstance(function, str) or not function:
        request_error = "function must be a non-empty string"
    elif not isinstance(gpu, str) or not gpu:
        request_error = "gpu must be a non-empty registered profile name"
    elif fallback_policy not in ("capacity", "strict"):
        request_error = "fallback_policy must be 'capacity' or 'strict'"
    elif ir_only and device is not None:
        request_error = "ir_only=True and device are mutually exclusive"
    elif device is not None and (not isinstance(device, int) or device < 0):
        request_error = "device must be a non-negative integer"
    elif factory_args is not None and not isinstance(factory_args, dict):
        request_error = "factory_args must be a dictionary"
    elif specialization is not None and not isinstance(specialization, dict):
        request_error = "specialization must be a dictionary"
    elif compile_options is not None and not isinstance(compile_options, dict):
        request_error = "compile_options must be a dictionary"
    if request_error is None:
        try:
            from .contracts import normalize_target_arch
            from .gpu_registry import DEFAULT_GPU_REGISTRY

            DEFAULT_GPU_REGISTRY.resolve(gpu)
            if target is not None:
                normalize_target_arch(target)
        except (KeyError, TypeError, ValueError) as exc:
            request_error = f"invalid GPU/target request: {exc}"
    if request_error is not None:
        return AdapterProfileReport(
            None,
            None,
            None,
            stages=(
                entry_timer.finish(
                    "failed",
                    diagnostics=(
                        Diagnostic(
                            "USER_INPUT_INVALID",
                            "error",
                            request_error,
                            category="user",
                            stage="entry",
                            boundary="adapter.profile.request",
                        ),
                    ),
                ),
            ),
            analysis_provenance=AnalysisProvenance(
                adapter_version="0.2.0",
                analysis_timestamp_utc=timestamp,
                analysis_duration_s=perf_counter() - started,
            ),
        )
    entry_spec = KernelEntry(
        file=file,
        function=function,
        factory_args=dict(factory_args or {}),
        specialization=dict(specialization or {}),
        prim_func_name=prim_func,
        source_root=source_root,
    )
    try:
        resolved = resolve_kernel_entry(entry_spec)
    except EntryResolutionError as exc:
        return AdapterProfileReport(
            None,
            None,
            None,
            stages=(entry_timer.finish("failed", diagnostics=(exc.diagnostic,)),),
            analysis_provenance=AnalysisProvenance(
                adapter_version="0.2.0",
                analysis_timestamp_utc=timestamp,
                analysis_duration_s=perf_counter() - started,
            ),
        )
    entry_stage = entry_timer.finish(
        "complete",
        artifact_hashes={
            "source_file": resolved.artifact.source_file_hash,
            "prim_func": resolved.artifact.prim_func_structural_hash,
        },
    )
    report = _profile_with_environment(
        resolved.prim_func,
        kernel_id=str(profile_options.pop("kernel_id", resolved.artifact.prim_func_name)),
        gpu=gpu,
        target=target,
        ir_only=ir_only,
        device=device,
        calibration=calibration,
        fallback_policy=fallback_policy,
        cache_dir=cache_dir,
        artifact_dir=artifact_dir,
        compile_options=compile_options,
        profile_options={
            **profile_options,
            "specialization": specialization,
            "source_ref": f"{resolved.artifact.canonical_file}:{function}",
        },
    )
    return replace(
        report,
        stages=(entry_stage, *report.stages),
        entry=resolved.artifact,
        analysis_provenance=AnalysisProvenance(
            adapter_version="0.2.0",
            entry_hash=resolved.artifact.prim_func_structural_hash,
            target_arch=report.analysis_provenance.target_arch if report.analysis_provenance else target,
            gpu_profile=(report.analysis_provenance.gpu_profile if report.analysis_provenance else gpu),
            tilelang_version=(report.compilation.tilelang_version if report.compilation else None),
            tilelang_commit=(report.compilation.tilelang_commit if report.compilation else None),
            tvm_version=(report.compilation.tvm_version if report.compilation else None),
            cuda_toolkit_version=(report.compilation.cuda_toolkit_version if report.compilation else None),
            tilesight_version=(report.analysis_provenance.tilesight_version if report.analysis_provenance else None),
            tilesight_commit=(report.analysis_provenance.tilesight_commit if report.analysis_provenance else None),
            target_kind=(report.analysis_provenance.target_kind if report.analysis_provenance else "cuda"),
            analysis_timestamp_utc=timestamp,
            analysis_duration_s=perf_counter() - started,
            stage_artifact_hashes={
                item.stage: dict(item.artifact_hashes)
                for item in (entry_stage, *report.stages)
            },
        ),
    )


def _replace_stage(stages: tuple[StageResult, ...], stage: StageResult) -> tuple[StageResult, ...]:
    values = [item for item in stages if item.stage != stage.stage]
    order = {name: index for index, name in enumerate(("entry", "semantic", "compilation", "physical", "calibration", "lowering", "model"))}
    values.append(stage)
    return tuple(sorted(values, key=lambda item: order.get(item.stage, len(order))))


def _select_calibration(
    calibration: Any,
    gpu_profile: Any,
    fallback_policy: str,
    *,
    registry: Any | None = None,
) -> tuple[CalibrationSelection, StageResult]:
    from .calibration_registry import CalibrationRegistry, default_calibration_registry

    if fallback_policy not in ("capacity", "strict"):
        raise ValueError("fallback_policy must be 'capacity' or 'strict'")
    timer = StageTimer("calibration")
    if calibration is None:
        return (
            CalibrationSelection(None, None, None, fallback_policy=fallback_policy),
            timer.finish("skipped", coverage={"reason": "no pack requested"}),
        )
    registry = registry or (
        calibration
        if isinstance(calibration, CalibrationRegistry)
        else default_calibration_registry()
    )
    requested = gpu_profile.default_calibration_pack if calibration == "auto" else calibration
    if requested is None:
        return (
            CalibrationSelection(str(calibration), None, None, fallback_policy=fallback_policy),
            timer.finish("skipped", coverage={"reason": "GPU profile has no default pack"}),
        )
    try:
        manifest = registry.resolve(requested)
    except Exception as exc:
        diagnostic = diagnostic_from_exception(
            exc,
            code="CALIBRATION_PACK_LOAD_FAILED",
            boundary="adapter.calibration.resolve",
            severity="error",
            message="calibration pack could not be loaded",
            category="environment",
            stage="calibration",
        )
        return (
            CalibrationSelection(str(requested), None, None, fallback_policy=fallback_policy),
            timer.finish("failed", diagnostics=(diagnostic,)),
        )
    selection = CalibrationSelection(
        requested=str(requested),
        pack_id=manifest.pack_id,
        manifest_digest=manifest.manifest_digest,
        entry_digests=tuple(entry.payload_digest for entry in manifest.entries),
        fallback_policy=fallback_policy,
        match_summary={"available": len(manifest.entries), "bound": 0},
    )
    return selection, timer.finish(
        "complete",
        coverage={"entries_verified": len(manifest.entries), "cost_binding_deferred": True},
        artifact_hashes={"manifest": manifest.manifest_digest},
    )


def _profile_with_environment(
    prim_func: Any,
    *,
    kernel_id: str,
    gpu: str,
    target: str | None,
    ir_only: bool,
    device: int | None,
    calibration: Any,
    fallback_policy: str,
    cache_dir: str | None,
    artifact_dir: str | None,
    compile_options: dict[str, Any] | None,
    profile_options: dict[str, Any],
) -> AdapterProfileReport:
    from .calibration_registry import CalibrationRegistry, default_calibration_registry
    from .compiler import TileLangCompiler
    from .contracts import git_source_commit, normalize_target_arch
    from .device import query_cuda_device
    from .gpu_registry import DEFAULT_GPU_REGISTRY

    started = perf_counter()
    timestamp = datetime.now(timezone.utc).isoformat()
    if ir_only and device is not None:
        raise ValueError("ir_only=True and device are mutually exclusive")
    gpu_profile = DEFAULT_GPU_REGISTRY.resolve(gpu)
    target_arch = normalize_target_arch(target or gpu_profile.compile_target)
    arch = profile_options.pop("arch", None) or gpu_profile.make_tilesight_arch()
    compile_stage_timer = StageTimer("compilation", requested=not ir_only)
    compilation = None
    device_info = None
    compile_diagnostics = ()
    if ir_only:
        compilation_stage = compile_stage_timer.finish("skipped", coverage={"ir_only": True})
    else:
        compile_result = TileLangCompiler(cache_dir=cache_dir).compile(
            prim_func,
            target_arch=target_arch,
            compile_options=compile_options,
            artifact_dir=artifact_dir,
        )
        compilation = compile_result.artifact
        compile_diagnostics = compile_result.diagnostics
        compilation_stage = compile_stage_timer.finish(
            "complete" if compilation is not None else "failed",
            diagnostics=compile_diagnostics,
            coverage={"cache_hit": bool(compilation and compilation.cache_hit)},
            artifact_hashes=(
                {}
                if compilation is None
                else {key: value for key, value in {"source": compilation.source_hash, "binary": compilation.binary_hash}.items() if value}
            ),
        )
    calibration_registry = (
        calibration
        if isinstance(calibration, CalibrationRegistry)
        else default_calibration_registry()
    )
    selection, calibration_stage = _select_calibration(
        calibration,
        gpu_profile,
        fallback_policy,
        registry=calibration_registry,
    )
    calibration_manifest = (
        None
        if selection.pack_id is None
        else calibration_registry.resolve(selection.pack_id)
    )
    if compilation is not None and compilation.function_attributes:
        attributes = compilation.function_attributes
        profile_options.setdefault("dynamic_smem_bytes", attributes.get("dynamic_smem_bytes"))
        profile_options.setdefault("static_smem_bytes", attributes.get("static_smem_bytes"))
    component_oracles: list[Any] = []

    def make_cost_oracle(bundle: Any) -> Any:
        if calibration_manifest is None:
            return None
        from .calibration import profile_from_tilesight_arch
        from .costs import ModelFeasibleBoundPlanCostOracle
        from .workload_models import (
            CalibrationApplicability,
            CompatibilityConstraints,
            ContextualCompositeCostOracle,
            TargetCapabilities,
            default_workload_model_registry,
        )

        fallback = (
            ModelFeasibleBoundPlanCostOracle(
                profile_from_tilesight_arch(arch, architecture=target_arch)
            )
            if fallback_policy == "capacity"
            else None
        )
        components = default_workload_model_registry(
            TargetCapabilities("cuda", target_arch, bundle.schema_version)
        )
        applicability = CalibrationApplicability(
            "cuda",
            target_arch,
            sm_clock_mhz=gpu_profile.model_sm_clock_mhz,
            clock_lock_state=gpu_profile.model_clock_lock_state,
            compatibility=CompatibilityConstraints(
                adapter_versions=("0.2.0",),
                tilelang_versions=(
                    ()
                    if compilation is None or compilation.tilelang_version == "unknown"
                    else (compilation.tilelang_version,)
                ),
                cuda_versions=(
                    ()
                    if compilation is None or compilation.cuda_toolkit_version is None
                    else (compilation.cuda_toolkit_version,)
                ),
            ),
        )
        oracle = ContextualCompositeCostOracle(
            bundle,
            components,
            calibration_registry,
            calibration_manifest,
            applicability,
            fallback_oracle=fallback,
        )
        component_oracles.append(oracle)
        return oracle

    report = profile_primfunc(
        prim_func,
        kernel_id=kernel_id,
        target_arch=target_arch,
        arch=arch,
        fallback_policy=fallback_policy,
        cost_oracle_factory=(make_cost_oracle if calibration_manifest is not None else None),
        generated_device_source=(None if compilation is None else compilation.generated_device_source),
        physical_arch_limits=gpu_profile.physical_limits,
        **profile_options,
    )
    if component_oracles:
        from .serialization import to_jsonable

        oracle = component_oracles[-1]
        bindings = tuple(oracle.audit_sink.bindings)
        compositions = tuple(oracle.audit_sink.compositions)
        matches = tuple(item for binding in bindings for item in binding.matches)
        exact = sum(item.status == "exact" for item in matches)
        missing = sum(item.status == "missing" for item in matches)
        selection = replace(
            selection,
            match_summary={
                "available": len(calibration_manifest.entries),
                "wave_bindings": len(bindings),
                "exact": exact,
                "missing": missing,
            },
        )
        calibration_stage = replace(
            calibration_stage,
            coverage={
                **calibration_stage.coverage,
                "cost_binding_deferred": False,
                "wave_bindings": len(bindings),
                "exact_matches": exact,
                "missing_matches": missing,
            },
        )
        outcome = report.outcome
        if outcome is not None:
            outcome = replace(
                outcome,
                coverage={
                    **outcome.coverage,
                    "cost": _composition_cost_coverage(bindings, compositions),
                },
            )
        report = replace(
            report,
            outcome=outcome,
            lowering_summary={
                **report.lowering_summary,
                "cost_binding_plans": to_jsonable(bindings),
                "cost_composition_reports": to_jsonable(compositions),
                "component_registry_digest": oracle.component_registry.snapshot_digest,
            },
        )
    stages = _replace_stage(report.stages, compilation_stage)
    physical = next(item for item in stages if item.stage == "physical")
    physical_diagnostics = list(physical.diagnostics)
    if device is not None:
        device_info, query_diagnostics = query_cuda_device(device)
        physical_diagnostics.extend(query_diagnostics)
        if device_info is not None:
            physical_diagnostics.extend(DEFAULT_GPU_REGISTRY.validate_device(gpu_profile, device_info))
    if ir_only:
        physical = StageResult("physical", "skipped", requested=False, coverage={"ir_only": True})
    elif compilation is None:
        physical = StageResult(
            "physical",
            "failed",
            diagnostics=compile_diagnostics,
            coverage={"generated_source": False},
        )
    else:
        physical_status = (
            "failed"
            if physical.status == "failed"
            else "partial"
            if any(item.severity == "error" for item in physical_diagnostics)
            else physical.status
        )
        physical = replace(physical, status=physical_status, requested=True, diagnostics=tuple(physical_diagnostics))
    stages = _replace_stage(stages, physical)
    stages = _replace_stage(stages, calibration_stage)
    try:
        import tilesight

        tilesight_version = _package_version(tilesight, "tilesight")
        tilesight_commit = git_source_commit(getattr(tilesight, "__file__", None))
    except Exception:
        tilesight_version = None
        tilesight_commit = None
    return replace(
        report,
        stages=stages,
        compilation=compilation,
        device=device_info,
        calibration=selection,
        analysis_provenance=AnalysisProvenance(
            adapter_version="0.2.0",
            tilelang_version=(compilation.tilelang_version if compilation else None),
            tilelang_commit=(compilation.tilelang_commit if compilation else None),
            tvm_version=(compilation.tvm_version if compilation else None),
            cuda_toolkit_version=(compilation.cuda_toolkit_version if compilation else None),
            tilesight_version=tilesight_version,
            tilesight_commit=tilesight_commit,
            target_kind="cuda",
            target_arch=target_arch,
            gpu_profile=gpu_profile.name,
            stage_artifact_hashes={item.stage: dict(item.artifact_hashes) for item in stages},
            analysis_timestamp_utc=timestamp,
            analysis_duration_s=perf_counter() - started,
        ),
    )
