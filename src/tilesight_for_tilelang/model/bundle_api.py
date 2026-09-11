"""v0.3 public orchestration over the audited semantic DAG lowering path."""

from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timezone
from hashlib import sha256
from importlib import metadata as importlib_metadata
from pathlib import Path
from time import perf_counter
from typing import Any, Literal

from tilesight_for_tilelang.model.frontend.census import census_snapshot
from tilesight_for_tilelang.model.provenance import git_source_commit
from tilesight_for_tilelang.contracts import (
    content_digest,
    normalize_target_arch,
)
from tilesight_for_tilelang.contracts.errors import (
    ARTIFACT_INVALID,
    EXTERNAL_COMPONENT_FAILED,
    diagnostic_from_exception,
)
from tilesight_for_tilelang.instrumentation import StageProgressObserver, StageTimer
from tilesight_for_tilelang.model.frontend.ir import structural_hash
from tilesight_for_tilelang.contracts.core import (
    AnalysisProvenance,
    Diagnostic,
    IRSnapshot,
    KernelEntry,
    Provenance,
    StageResult,
)
from tilesight_for_tilelang.numeric_progress import NumericProgressObserver, NumericRequestPlanItem
from tilesight_for_tilelang.public_contracts import (
    AdapterProfileReport,
    CacheAccessReport,
    CacheHierarchyReport,
    CacheModelAssumptions,
    CacheProjectionBlockerReport,
    CacheTraversalProvenance,
    CacheUtilizationFinding,
    MemoryTrafficReport,
    ModelPerformanceReport,
    NativeEstimate,
    NumericRequestResult,
    PeriodicEstimate,
    RequestMemoryAnalysis,
    SharedMemoryPhaseReport,
    WorkCalibrationSelection,
)

_ADAPTER_VERSION = "0.3.0"


def _python_source_tree_digest(module_file: str | None) -> str | None:
    if module_file is None:
        return None
    root = Path(module_file).resolve().parent
    files = sorted(root.rglob("*.py"))
    if not files:
        return None
    digest = sha256()
    for path in files:
        relative = path.relative_to(root).as_posix().encode("utf-8")
        payload = path.read_bytes()
        digest.update(len(relative).to_bytes(8, "big"))
        digest.update(relative)
        digest.update(len(payload).to_bytes(8, "big"))
        digest.update(payload)
    return digest.hexdigest()


def _package_version(module: Any, distribution_name: str) -> str:
    declared = getattr(module, "__version__", None)
    if declared not in (None, ""):
        return str(declared)
    try:
        return str(importlib_metadata.version(distribution_name))
    except Exception:
        return "unknown"


def _as_primfunc(value: Any) -> Any:
    if type(value).__name__ == "PrimFunc":
        return value
    functions = getattr(value, "functions", None)
    if functions is not None:
        primfuncs = [
            item for item in functions.values() if type(item).__name__ == "PrimFunc"
        ]
        if len(primfuncs) == 1:
            return primfuncs[0]
        raise ValueError(
            f"Expected one PrimFunc in IRModule, found {len(primfuncs)}; "
            "select the PrimFunc explicitly"
        )
    raise TypeError(
        f"Expected a TIRX PrimFunc or single-function IRModule, got {type(value)!r}"
    )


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
    snapshot = IRSnapshot(
        prim_func=prim_func,
        entry_name=str(prim_func.attrs.get("global_symbol", "main")),
        provenance=Provenance(
            tilelang_version=str(getattr(tilelang, "__version__", "unknown")),
            tilelang_commit=tilelang_commit,
            target_arch=target_arch,
            checkpoint="semantic_tir",
            specialization=dict(specialization or {}),
            structural_hash=structural_hash(prim_func, script),
            source_ref=source_ref,
        ),
        script=script,
    )
    return snapshot, census_snapshot(snapshot)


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
    """Build the validated Semantic Fact IR without invoking a legacy projector."""

    from tilesight_for_tilelang.model.semantics.extract import extract_semantic_analysis_bundle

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


def _diagnostic(
    error: BaseException,
    *,
    code: str,
    boundary: str,
    message: str,
    stage: str,
    category: str = "internal",
) -> Diagnostic:
    return diagnostic_from_exception(
        error,
        code=code,
        boundary=getattr(error, "boundary", boundary),
        message=message,
        category=category,
        stage=stage,
    )


def _failed_report(
    stage: str,
    diagnostic: Diagnostic,
    *,
    started: float | None = None,
    timestamp: str | None = None,
) -> AdapterProfileReport:
    timer = StageTimer(stage)
    return AdapterProfileReport(
        census=None,
        semantic_plan=None,
        semantic_analysis=None,
        readiness=None,
        stages=(timer.finish("failed", diagnostics=(diagnostic,)),),
        analysis_provenance=AnalysisProvenance(
            adapter_version=_ADAPTER_VERSION,
            analysis_timestamp_utc=timestamp,
            analysis_duration_s=(None if started is None else perf_counter() - started),
        ),
    )


def _load_profile(calibration: Any) -> tuple[Any | None, WorkCalibrationSelection]:
    from tilesight_for_tilelang.model.lowering import (
        WorkCostProfile,
        default_work_cost_profile_path,
        load_work_cost_profile,
    )

    if calibration is None:
        return None, WorkCalibrationSelection(None, None, None)
    if isinstance(calibration, WorkCostProfile):
        profile = calibration
        requested = profile.profile_id
    else:
        requested = str(calibration)
        if requested == "auto":
            path = default_work_cost_profile_path()
        else:
            candidate = Path(requested).expanduser()
            path = (
                candidate
                if candidate.is_file()
                else default_work_cost_profile_path(requested)
            )
        profile = load_work_cost_profile(path)
    return profile, WorkCalibrationSelection(
        requested=requested,
        profile_id=profile.profile_id,
        profile_digest=profile.profile_digest,
        target_arch=profile.target_arch,
        gpu_name=profile.gpu_name,
        sm_clock_mhz=profile.sm_clock_mhz,
        clock_lock_state=profile.clock_lock_state,
        model_count=len(profile.models),
        source_count=len(profile.sources),
    )


def _traffic_report(value: Any) -> MemoryTrafficReport:
    dirty_names = (
        "dirty_created_bytes",
        "dirty_eviction_writeback_bytes",
        "dirty_terminal_flush_bytes",
        "dirty_resident_bytes",
    )
    dirty_values = {
        name: getattr(value, name) if hasattr(value, name) else None
        for name in dirty_names
    }
    return MemoryTrafficReport(
        payload_read_bytes=value.payload_read_bytes,
        payload_write_bytes=value.payload_write_bytes,
        l1_5_request_bytes=value.l1_5_request_bytes,
        l2_request_bytes=value.l2_request_bytes,
        ddr_read_bytes=value.ddr_read_bytes,
        ddr_write_bytes=value.ddr_write_bytes,
        rfo_bytes=value.rfo_bytes,
        dirty_created_bytes=dirty_values["dirty_created_bytes"],
        dirty_eviction_writeback_bytes=dirty_values["dirty_eviction_writeback_bytes"],
        dirty_terminal_flush_bytes=dirty_values["dirty_terminal_flush_bytes"],
        dirty_resident_bytes=dirty_values["dirty_resident_bytes"],
        transaction_amplification_bytes=value.transaction_amplification_bytes,
    )


def _memory_analysis(
    value: Any, *, l2_hit_rate_threshold: float
) -> RequestMemoryAnalysis:
    integration = value.cache_integration
    if integration.status in {"cache_fallback", "cache_failed"}:
        return RequestMemoryAnalysis(
            request_id=value.request_id,
            status=integration.status,
            used_for_latency=False,
            hierarchy=(),
            phase_bindings=(),
            cache_findings=(
                CacheUtilizationFinding(
                    None,
                    None,
                    l2_hit_rate_threshold,
                    None,
                    None,
                    "insufficient_evidence",
                ),
            ),
            shared_memory_phases=(),
            semantic_shared_bytes_per_cta=None,
            compiled_static_smem_bytes_per_cta=None,
            compiled_dynamic_smem_bytes_per_cta=None,
            capacity_bytes_per_sm=None,
            smem_allocation_basis="unknown",
            smem_only_resident_ctas_per_sm_limit=None,
            reason_code=integration.reason_code,
            reason=integration.reason,
            blockers=tuple(
                CacheProjectionBlockerReport(
                    item.region_id,
                    item.code,
                    item.message,
                    item.uncovered_access_ids,
                )
                for item in integration.blockers
            ),
        )

    hierarchy = []
    findings = []
    assumptions: list[str] = []
    evidence_by_digest = {
        content_digest(item): item for item in integration.hierarchy_evidence
    }
    for digest, evidence in evidence_by_digest.items():
        accesses = tuple(
            CacheAccessReport(
                access_name=item.cache_access_name,
                semantic_access_ids=item.semantic_access_ids,
                resolved_phase_id=item.phase_id,
                semantic_placement=item.semantic_placement,
                tilesight_placement=item.tilesight_placement,
                modeled_occurrence_scope=item.modeled_occurrence_scope,
                request_count=item.request_count,
                l1_5_hit_rate=item.l1_5_hit_rate,
                l2_served_rate=item.l2_served_rate,
                l2_hit_rate_of_l1_5_misses=(item.l2_hit_rate_of_l1_5_misses),
                ddr_miss_rate=item.ddr_miss_rate,
                traffic=_traffic_report(item),
            )
            for item in evidence.per_access
        )
        hierarchy.append(
            CacheHierarchyReport(
                evidence_digest=digest,
                schema_version=evidence.schema_version,
                request_digest=evidence.request_digest,
                cache_problem_digest=evidence.cache_problem_digest,
                tilesight_revision=evidence.tilesight_revision,
                status=evidence.status,
                aggregate_l1_5_hit_rate=evidence.aggregate_l1_5_hit_rate,
                aggregate_l2_hit_rate_of_l1_5_misses=(
                    evidence.aggregate_l2_hit_rate_of_l1_5_misses
                ),
                aggregate_ddr_miss_rate=evidence.aggregate_ddr_miss_rate,
                traffic=_traffic_report(evidence.total_traffic),
                accesses=accesses,
                model_assumptions=CacheModelAssumptions(
                    model_revision=evidence.model_assumptions.model_revision,
                    backend=evidence.model_assumptions.backend,
                    distance_unit=evidence.model_assumptions.distance_unit,
                    reuse_unit_bytes=evidence.model_assumptions.reuse_unit_bytes,
                    reuse_unit_policy=(evidence.model_assumptions.reuse_unit_policy),
                    l2_associativity=evidence.model_assumptions.l2_associativity,
                    l2_cacheline_bytes=(evidence.model_assumptions.l2_cacheline_bytes),
                    field_sources=evidence.model_assumptions.field_sources,
                ),
                traversal_provenance=CacheTraversalProvenance(
                    kind=evidence.traversal_provenance.kind,
                    source=evidence.traversal_provenance.source,
                    sm_count=evidence.traversal_provenance.sm_count,
                    row_panel=evidence.traversal_provenance.row_panel,
                    wave_size=evidence.traversal_provenance.wave_size,
                ),
                assumptions=evidence.assumptions,
                diagnostics=evidence.diagnostics,
            )
        )
        observations = (
            (
                None,
                evidence.aggregate_l2_hit_rate_of_l1_5_misses,
                evidence.total_traffic.l2_request_bytes,
            ),
            *(
                (
                    item.cache_access_name,
                    item.l2_hit_rate_of_l1_5_misses,
                    item.l2_request_bytes,
                )
                for item in evidence.per_access
            ),
        )
        findings.extend(
            CacheUtilizationFinding(
                digest,
                access_name,
                l2_hit_rate_threshold,
                observed,
                l2_request_bytes,
                (
                    "predicted_issue"
                    if l2_request_bytes > 0 and observed < l2_hit_rate_threshold
                    else "not_detected"
                ),
            )
            for access_name, observed, l2_request_bytes in observations
        )
        assumptions.extend(evidence.assumptions)

    shared = []
    for evidence in integration.shared_memory_evidence:
        services = []
        limiting = False
        for resolution in value.cost_resolutions:
            if resolution.phase_id != evidence.phase_id or resolution.evidence is None:
                continue
            phase = resolution.evidence
            resource = next(
                (item for item in phase.resources if item.resource == "memory.smem"),
                None,
            )
            if resource is None:
                continue
            services.append(resource.service_time_s)
            limiting = limiting or abs(
                resource.offset_s + resource.service_time_s - phase.latency_s
            ) <= max(phase.latency_s * 1e-9, 1e-18)
        if not services:
            raise ValueError(
                "shared-memory evidence has no consumed memory.smem phase cost"
            )
        shared.append(
            SharedMemoryPhaseReport(
                tilesight_phase_id=evidence.phase_id,
                semantic_operation_ids=evidence.semantic_operation_ids,
                read_bytes_per_occurrence=evidence.read_bytes_per_occurrence,
                write_bytes_per_occurrence=evidence.write_bytes_per_occurrence,
                service_time_s_min=min(services, default=0.0),
                service_time_s_max=max(services, default=0.0),
                limits_phase_latency=limiting,
                evidence_digest=evidence.evidence_digest,
            )
        )
    allocation = None
    allocation_basis = "unknown"
    compiled_static = integration.compiled_static_smem_bytes_per_cta
    compiled_dynamic = integration.compiled_dynamic_smem_bytes_per_cta
    semantic_shared = integration.semantic_shared_bytes_per_cta
    compiled_complete = compiled_static is not None and compiled_dynamic is not None
    if compiled_complete:
        compiled_allocation = compiled_static + compiled_dynamic
        if compiled_allocation > 0:
            allocation = compiled_allocation
            allocation_basis = "compiled"
        elif semantic_shared in {None, 0}:
            allocation_basis = "none"
    elif semantic_shared is not None and semantic_shared > 0:
        allocation = semantic_shared
        allocation_basis = "semantic_declared"
    elif semantic_shared == 0 and compiled_static is None and compiled_dynamic is None:
        allocation_basis = "none"
    limit = (
        None
        if not allocation or integration.capacity_bytes_per_sm is None
        else integration.capacity_bytes_per_sm // allocation
    )
    if shared:
        assumptions.append("shared-memory service assumes ideal conflict-free banks")
    return RequestMemoryAnalysis(
        request_id=value.request_id,
        status=integration.status,
        used_for_latency=True,
        hierarchy=tuple(hierarchy),
        phase_bindings=integration.phase_bindings,
        cache_findings=tuple(findings),
        shared_memory_phases=tuple(shared),
        semantic_shared_bytes_per_cta=integration.semantic_shared_bytes_per_cta,
        compiled_static_smem_bytes_per_cta=(
            integration.compiled_static_smem_bytes_per_cta
        ),
        compiled_dynamic_smem_bytes_per_cta=(
            integration.compiled_dynamic_smem_bytes_per_cta
        ),
        capacity_bytes_per_sm=integration.capacity_bytes_per_sm,
        smem_allocation_basis=allocation_basis,
        smem_only_resident_ctas_per_sm_limit=limit,
        assumptions=tuple(dict.fromkeys(assumptions)),
    )


def _numeric_result(
    value: Any, *, l2_hit_rate_threshold: float = 0.5
) -> NumericRequestResult:
    from tilesight_for_tilelang.model.lowering.results import FullNativeArtifact, PeriodicArtifact

    periodic: tuple[PeriodicEstimate, ...] = ()
    native = None
    if isinstance(value.artifact, PeriodicArtifact):
        periodic = tuple(
            PeriodicEstimate(
                region_id=item.region_id,
                selected_ii_s=item.selected_ii_s,
                best_ii_s=item.best_ii_s,
                worst_ii_s=item.worst_ii_s,
                resource_ii_s=item.resource_ii_s,
                recurrence_ii_s=item.recurrence_ii_s,
                credit_ii_s=item.credit_ii_s,
                search_complete=item.search_complete,
                endpoint_scope=item.endpoint_scope,
                phase_starts=item.phase_starts,
                resource_orders=item.resource_orders,
                orderings_explored=item.orderings_explored,
            )
            for _region_id, item in sorted(value.artifact.schedules.items())
        )
    elif isinstance(value.artifact, FullNativeArtifact):
        native = NativeEstimate(
            kernel_body_s=value.artifact.kernel_body_s,
            total_s=value.artifact.total_s,
            per_work_unit_s=value.artifact.per_work_unit_s,
            resident_ctas_per_sm=value.artifact.resident_ctas_per_sm,
            effective_resident_ctas_per_sm=(
                value.artifact.effective_resident_ctas_per_sm
            ),
            waves=value.artifact.waves,
        )
    profile_ids = tuple(
        sorted(
            {
                item.evidence.profile_id
                for item in value.cost_resolutions
                if item.evidence is not None
            }
        )
    )
    return NumericRequestResult(
        request_id=value.request_id,
        request_scope=value.request_scope,
        numeric_scope=value.numeric_scope,
        overall_status=value.overall_status,
        executable_scope=value.executable_scope,
        error_code=value.error_code,
        periodic=periodic,
        native=native,
        phase_cost_count=len(value.cost_resolutions),
        context_count=len(value.cost_contexts),
        profile_ids=profile_ids,
        diagnostics=value.diagnostics,
        memory_analysis=_memory_analysis(
            value, l2_hit_rate_threshold=l2_hit_rate_threshold
        ),
    )


def _readiness_status(suite: Any) -> str:
    values = tuple(suite.reports.values())
    if any(item.readiness == "failed" for item in values):
        return "failed"
    if any(item.readiness != "complete_except_cost" for item in values):
        return "partial"
    return "complete"


def profile_primfunc(
    prim_func: Any,
    *,
    gpu: str,
    kernel_id: str = "kernel",
    target: str | None = None,
    ir_only: bool = False,
    device: int | None = None,
    calibration: Any = "auto",
    cache_dir: str | None = None,
    artifact_dir: str | None = None,
    compile_options: dict[str, Any] | None = None,
    specialization: dict[str, Any] | None = None,
    source_ref: str | None = None,
    tilelang_commit: str | None = None,
    extern_mode: Literal["audit", "strict"] = "audit",
    arch: Any | None = None,
    cache_l2_hit_rate_threshold: float = 0.5,
    numeric_progress_observer: NumericProgressObserver | None = None,
    stage_progress_observer: StageProgressObserver | None = None,
) -> AdapterProfileReport:
    """Profile one explicitly selected PrimFunc through the vNext DAG path."""

    from tilesight_for_tilelang.gpu_registry import DEFAULT_GPU_REGISTRY
    from tilesight_for_tilelang.model.lowering import (
        WorkCostEnvironment,
        build_stage4_reports,
        build_stage6_lowering_results,
    )
    from tilesight_for_tilelang.model.lowering.codec import encode_lowering_contract
    from tilesight_for_tilelang.model.codec import encode_analysis_plan_bundle

    started = perf_counter()
    timestamp = datetime.now(timezone.utc).isoformat()
    if stage_progress_observer is not None and not all(
        callable(getattr(stage_progress_observer, name, None))
        for name in ("begin", "complete")
    ):
        raise TypeError(
            "stage_progress_observer must implement begin() and complete()"
        )
    request_timer = StageTimer("request", observer=stage_progress_observer)
    try:
        if type(gpu) is not str or not gpu:
            raise ValueError("gpu must be a non-empty registered profile name")
        if type(kernel_id) is not str or not kernel_id:
            raise ValueError("kernel_id must be non-empty")
        if ir_only and device is not None:
            raise ValueError("ir_only=True and device are mutually exclusive")
        if device is not None and (type(device) is not int or device < 0):
            raise ValueError("device must be a non-negative integer")
        if compile_options is not None and type(compile_options) is not dict:
            raise TypeError("compile_options must be a plain dictionary")
        if (
            type(cache_l2_hit_rate_threshold) not in {int, float}
            or not 0.0 <= float(cache_l2_hit_rate_threshold) <= 1.0
        ):
            raise ValueError("cache_l2_hit_rate_threshold must lie in [0, 1]")
        if numeric_progress_observer is not None and not all(
            callable(getattr(numeric_progress_observer, name, None))
            for name in ("begin", "complete")
        ):
            raise TypeError(
                "numeric_progress_observer must implement begin() and complete()"
            )
        gpu_profile = DEFAULT_GPU_REGISTRY.resolve(gpu)
        target_arch = normalize_target_arch(target or gpu_profile.compile_target)
    except (KeyError, TypeError, ValueError) as error:
        return _failed_report(
            "request",
            _diagnostic(
                error,
                code="USER_INPUT_INVALID",
                boundary="adapter.profile.request",
                message="public profile request is invalid",
                stage="request",
                category="user",
            ),
            started=started,
            timestamp=timestamp,
        )
    stages: list[StageResult] = [request_timer.finish("complete")]

    semantic_timer = StageTimer("semantic", observer=stage_progress_observer)
    try:
        snapshot, census, bundle = analyze_semantic_primfunc_vnext(
            prim_func,
            kernel_id=kernel_id,
            target_arch=target_arch,
            specialization=specialization,
            source_ref=source_ref,
            tilelang_commit=tilelang_commit,
            extern_mode=extern_mode,
        )
        semantic_plan = encode_analysis_plan_bundle(bundle)
    except KeyboardInterrupt:
        raise
    except Exception as error:
        diagnostic = _diagnostic(
            error,
            code=(
                ARTIFACT_INVALID
                if isinstance(error, (TypeError, ValueError))
                else EXTERNAL_COMPONENT_FAILED
            ),
            boundary="adapter.semantic_analysis",
            message="semantic TIR analysis failed",
            stage="semantic",
        )
        stages.append(semantic_timer.finish("failed", diagnostics=(diagnostic,)))
        return AdapterProfileReport(
            None,
            None,
            None,
            None,
            stages=tuple(stages),
            analysis_provenance=AnalysisProvenance(
                adapter_version=_ADAPTER_VERSION,
                target_arch=target_arch,
                gpu_profile=gpu_profile.name,
                analysis_timestamp_utc=timestamp,
                analysis_duration_s=perf_counter() - started,
            ),
        )
    stages.append(
        semantic_timer.finish(
            "complete",
            coverage={
                "semantic_operations": len(bundle.semantic.operations),
                "census_calls": sum(census.call_op_counts.values()),
            },
            diagnostics=bundle.semantic.diagnostics,
            artifact_hashes={"semantic_facts": bundle.facts_digest},
        )
    )

    compilation = None
    compile_timer = StageTimer(
        "compilation",
        requested=not ir_only,
        observer=stage_progress_observer,
    )
    if ir_only:
        stages.append(compile_timer.finish("skipped", coverage={"ir_only": True}))
    else:
        try:
            from tilesight_for_tilelang.model.frontend.compiler import TileLangCompiler

            compile_result = TileLangCompiler(cache_dir=cache_dir).compile(
                snapshot.prim_func,
                target_arch=target_arch,
                compile_options=compile_options,
                artifact_dir=artifact_dir,
            )
            compilation = compile_result.artifact
            compile_status = "complete" if compilation is not None else "failed"
            stages.append(
                compile_timer.finish(
                    compile_status,
                    coverage={
                        "cache_hit": bool(compilation and compilation.cache_hit),
                        "fresh_compile": bool(
                            compilation and not compilation.cache_hit
                        ),
                    },
                    diagnostics=compile_result.diagnostics,
                    artifact_hashes=(
                        {}
                        if compilation is None
                        else {
                            key: value
                            for key, value in {
                                "source": compilation.source_hash,
                                "binary": compilation.binary_hash,
                            }.items()
                            if value is not None
                        }
                    ),
                )
            )
        except KeyboardInterrupt:
            raise
        except Exception as error:
            diagnostic = _diagnostic(
                error,
                code=EXTERNAL_COMPONENT_FAILED,
                boundary="tilelang.compile",
                message="TileLang compilation failed",
                stage="compilation",
                category="environment",
            )
            stages.append(compile_timer.finish("failed", diagnostics=(diagnostic,)))

    # The resolved bundle is the single fact owner for every downstream
    # consumer.  Compilation artifacts must be attached before resolution;
    # readiness, cache projection and cost lowering must not each reconstruct
    # their own view of the program.
    resolution_timer = StageTimer(
        "fact_resolution", observer=stage_progress_observer
    )
    try:
        if compilation is not None:
            from tilesight_for_tilelang.physical_overlay import (
                CompiledResourceOccupancyInput,
                PhysicalArtifactInputs,
                build_physical_overlay,
                compiled_kernel_name_from_cuda,
            )

            bundle = build_physical_overlay(
                bundle,
                PhysicalArtifactInputs(
                    compilation,
                    kernel_name=compiled_kernel_name_from_cuda(
                        compilation.generated_device_source
                    ),
                    compiled_resource_occupancy=CompiledResourceOccupancyInput(
                        gpu_profile=gpu_profile.name,
                        max_threads_per_sm=(
                            gpu_profile.physical_limits.max_threads_per_sm
                        ),
                        max_ctas_per_sm=gpu_profile.physical_limits.max_ctas_per_sm,
                        registers_per_sm=gpu_profile.physical_limits.registers_per_sm,
                        shared_memory_bytes_per_sm=(
                            gpu_profile.physical_limits.shared_memory_bytes_per_sm
                        ),
                    ),
                ),
            )
        from tilesight_for_tilelang.model.graph.resolve import resolve_schedule

        bundle = resolve_schedule(bundle)
        semantic_plan = encode_analysis_plan_bundle(bundle)
        graph = bundle.resolved_schedule
        assert graph is not None
        stages.append(
            resolution_timer.finish(
                "complete",
                coverage={
                    "resolved_schedule": True,
                    "coverage_state": graph.coverage_state,
                    "phases": len(graph.phases),
                    "physical_overlay": bundle.physical_overlay is not None,
                },
                diagnostics=graph.diagnostics,
                artifact_hashes={"resolved_facts": bundle.facts_digest},
            )
        )
    except KeyboardInterrupt:
        raise
    except Exception as error:
        diagnostic = _diagnostic(
            error,
            code=ARTIFACT_INVALID,
            boundary="adapter.fact_resolution",
            message="physical facts and resolved schedule could not be assembled",
            stage="fact_resolution",
        )
        stages.append(resolution_timer.finish("failed", diagnostics=(diagnostic,)))

    device_info = None
    device_errors: tuple[Diagnostic, ...] = ()
    device_timer = StageTimer(
        "device", requested=not ir_only, observer=stage_progress_observer
    )
    if ir_only:
        stages.append(device_timer.finish("skipped", coverage={"ir_only": True}))
    else:
        from tilesight_for_tilelang.device import query_cuda_device

        device_info, query_diagnostics = query_cuda_device(
            0 if device is None else device
        )
        validation = (
            ()
            if device_info is None
            else DEFAULT_GPU_REGISTRY.validate_device(gpu_profile, device_info)
        )
        device_errors = tuple(
            item
            for item in (*query_diagnostics, *validation)
            if item.severity == "error"
        )
        stages.append(
            device_timer.finish(
                "failed" if device_info is None or device_errors else "complete",
                coverage={
                    "identity_present": device_info is not None,
                    "profile": gpu_profile.name,
                },
                diagnostics=(*query_diagnostics, *validation),
            )
        )

    selected_calibration = WorkCalibrationSelection(
        None if calibration is None else str(calibration), None, None
    )
    cost_profile = None
    calibration_timer = StageTimer(
        "calibration",
        requested=not ir_only and calibration is not None,
        observer=stage_progress_observer,
    )
    if ir_only or calibration is None:
        stages.append(
            calibration_timer.finish(
                "skipped",
                coverage={"reason": "ir_only" if ir_only else "not_requested"},
            )
        )
    else:
        try:
            cost_profile, selected_calibration = _load_profile(calibration)
            assert cost_profile is not None
            stages.append(
                calibration_timer.finish(
                    "complete",
                    coverage={
                        "models": len(cost_profile.models),
                        "sources": len(cost_profile.sources),
                    },
                    artifact_hashes={"profile": cost_profile.profile_digest},
                )
            )
        except KeyboardInterrupt:
            raise
        except Exception as error:
            diagnostic = _diagnostic(
                error,
                code="CALIBRATION_PACK_LOAD_FAILED",
                boundary="adapter.calibration.resolve",
                message="work-cost profile could not be loaded",
                stage="calibration",
                category="environment",
            )
            stages.append(calibration_timer.finish("failed", diagnostics=(diagnostic,)))

    # Bind every official call, cache projection and provenance record to the
    # TileSight package that this formal entry actually imported.  Internal
    # lower-level APIs retain their pinned default for reproducibility, but the
    # public route must not silently label current code with an older commit.
    import tilesight

    tilesight_revision = git_source_commit(getattr(tilesight, "__file__", None))
    if tilesight_revision is None:
        source_digest = _python_source_tree_digest(
            getattr(tilesight, "__file__", None)
        )
        tilesight_revision = (
            f"source-sha256:{source_digest}"
            if source_digest is not None
            else f"package:{_package_version(tilesight, 'tilesight')}"
        )
    tilesight_arch = arch or gpu_profile.make_tilesight_arch()
    readiness_timer = StageTimer("readiness", observer=stage_progress_observer)
    try:
        analysis, readiness = build_stage4_reports(
            bundle,
            case_id=kernel_id,
            arch=tilesight_arch,
            parameter_bindings=tuple(sorted((specialization or {}).items())),
            tilesight_revision=tilesight_revision,
        )
        semantic_analysis = encode_lowering_contract(analysis)
        readiness_payload = encode_lowering_contract(readiness)
        readiness_status = _readiness_status(readiness)
        blockers = tuple(
            diagnostic
            for report in readiness.reports.values()
            for diagnostic in report.blockers
        )
        stages.append(
            readiness_timer.finish(
                readiness_status,
                coverage={
                    "requests": len(readiness.reports),
                    "ready": sum(
                        item.readiness == "complete_except_cost"
                        for item in readiness.reports.values()
                    ),
                },
                diagnostics=blockers,
            )
        )
    except KeyboardInterrupt:
        raise
    except Exception as error:
        diagnostic = _diagnostic(
            error,
            code=EXTERNAL_COMPONENT_FAILED,
            boundary="adapter.tilesight_readiness",
            message="TileSight readiness assembly failed",
            stage="readiness",
        )
        stages.append(readiness_timer.finish("failed", diagnostics=(diagnostic,)))
        analysis = readiness = None
        semantic_analysis = readiness_payload = None

    numeric_results: tuple[NumericRequestResult, ...] = ()
    lowering_suite = None
    model_performance: ModelPerformanceReport | None = None
    model_requested = not ir_only and calibration is not None
    model_can_run = (
        not ir_only
        and calibration is not None
        and cost_profile is not None
        and device_info is not None
        and not device_errors
        and readiness is not None
        and bundle.resolved_schedule is not None
        and all(
            item.readiness == "complete_except_cost"
            for item in readiness.reports.values()
        )
    )
    model_timer = StageTimer(
        "model", requested=model_requested, observer=stage_progress_observer
    )
    if not model_can_run:
        stages.append(
            model_timer.finish(
                "skipped",
                coverage={
                    "ir_only": ir_only,
                    "calibration_available": cost_profile is not None,
                    "compilation_available": compilation is not None,
                    "device_validated": device_info is not None and not device_errors,
                    "readiness_complete": bool(
                        readiness is not None
                        and all(
                            item.readiness == "complete_except_cost"
                            for item in readiness.reports.values()
                        )
                    ),
                },
            )
        )
    else:
        try:
            import tilelang

            request_plans = tuple(
                NumericRequestPlanItem(
                    request_id=request_id,
                    request_scope=report.requested_scope,
                    request_digest=content_digest(
                        {
                            "schema_version": "numeric-request-plan/v1",
                            "request_template": report.request_template,
                            "static_closure_digest": (
                                None
                                if report.static_closure_receipt is None
                                else report.static_closure_receipt.closure_digest
                            ),
                        }
                    ),
                )
                for request_id, report in sorted(readiness.reports.items())
                if report.readiness == "complete_except_cost"
                and report.requested_scope is not None
            )
            plans_by_id = {item.request_id: item for item in request_plans}
            if numeric_progress_observer is not None:
                numeric_progress_observer.begin(request_plans)

            environment = WorkCostEnvironment(
                target_arch=target_arch,
                gpu_name=cost_profile.gpu_name,
                sm_clock_mhz=cost_profile.sm_clock_mhz,
                clock_lock_state=cost_profile.clock_lock_state,
                physical_sm_count=device_info.sm_count,
                tilelang_version=str(getattr(tilelang, "__version__", "unknown")),
            )
            captured_results: dict[str, NumericRequestResult] = {}

            def capture_numeric_result(item: Any) -> None:
                result = _numeric_result(
                    item,
                    l2_hit_rate_threshold=float(cache_l2_hit_rate_threshold),
                )
                plan_item = plans_by_id.get(result.request_id)
                if plan_item is None:
                    raise ValueError(
                        "numeric result has no matching pre-solver request plan"
                    )
                from tilesight_for_tilelang.model.validation.profile import (
                    require_valid_numeric_request_result,
                )

                require_valid_numeric_request_result(result)
                if numeric_progress_observer is not None:
                    numeric_progress_observer.complete(plan_item, result)
                captured_results[result.request_id] = result

            _analysis, _readiness, suite = build_stage6_lowering_results(
                bundle,
                case_id=kernel_id,
                profile=cost_profile,
                environment=environment,
                arch=tilesight_arch,
                parameter_bindings=tuple(sorted((specialization or {}).items())),
                tilesight_revision=tilesight_revision,
                result_observer=capture_numeric_result,
            )
            lowering_suite = suite
            if set(captured_results) != set(suite.results):
                raise ValueError("numeric result observer did not cover the suite")
            numeric_results = tuple(
                captured_results[request_id] for request_id in sorted(captured_results)
            )
            status = (
                "complete"
                if numeric_results
                and all(item.overall_status == "complete" for item in numeric_results)
                else "partial"
            )
            diagnostics = tuple(
                diagnostic
                for item in numeric_results
                for diagnostic in item.diagnostics
            )
            memory_costs = tuple(
                resolution.evidence
                for result in suite.results.values()
                for resolution in result.cost_resolutions
                if resolution.evidence is not None
                and resolution.evidence.memory_demand_digest is not None
            )
            stages.append(
                model_timer.finish(
                    status,
                    coverage={
                        "requests": len(numeric_results),
                        "phase_costs": sum(
                            item.phase_cost_count for item in numeric_results
                        ),
                        "contexts": sum(item.context_count for item in numeric_results),
                        "memory_cost_phases": len(memory_costs),
                        "memory_hierarchy_evidence_records": sum(
                            len(item.memory_hierarchy_evidence_digests)
                            for item in memory_costs
                        ),
                        "shared_memory_evidence_records": sum(
                            len(item.shared_memory_evidence_digests)
                            for item in memory_costs
                        ),
                    },
                    diagnostics=diagnostics,
                )
            )
        except KeyboardInterrupt:
            raise
        except Exception as error:
            diagnostic = _diagnostic(
                error,
                code=EXTERNAL_COMPONENT_FAILED,
                boundary="tilesight.official_model",
                message="official TileSight numeric lowering failed",
                stage="model",
            )
            stages.append(model_timer.finish("failed", diagnostics=(diagnostic,)))

    report_timer = StageTimer(
        "model_report", requested=model_requested, observer=stage_progress_observer
    )
    if lowering_suite is None or not numeric_results:
        stages.append(
            report_timer.finish(
                "partial" if model_requested else "skipped",
                coverage={
                    "model_results_available": lowering_suite is not None,
                    "numeric_results_available": bool(numeric_results),
                },
            )
        )
    else:
        try:
            from tilesight_for_tilelang.model.result_adapter import build_model_performance_report

            model_performance = build_model_performance_report(
                lowering_suite,
                numeric_results,
                bundle,
            )
            stages.append(
                report_timer.finish(
                    model_performance.status,
                    coverage={
                        "requests": len(model_performance.request_reports),
                        "phases": sum(
                            len(item.phases)
                            for item in model_performance.request_reports
                        ),
                        "evidence_records": len(
                            model_performance.evidence_inventory
                        ),
                    },
                    diagnostics=model_performance.diagnostics,
                )
            )
        except Exception as error:
            diagnostic = _diagnostic(
                error,
                code=ARTIFACT_INVALID,
                boundary="adapter.model_report",
                message="model performance report projection failed",
                stage="model_report",
            )
            stages.append(report_timer.finish("failed", diagnostics=(diagnostic,)))

    import tilelang

    try:
        import tvm
    except Exception:
        tvm = None
    provenance = AnalysisProvenance(
        adapter_version=_ADAPTER_VERSION,
        entry_hash=snapshot.provenance.structural_hash,
        tilelang_version=_package_version(tilelang, "tilelang"),
        tilelang_commit=tilelang_commit
        or git_source_commit(getattr(tilelang, "__file__", None)),
        tvm_version=None if tvm is None else _package_version(tvm, "apache-tvm"),
        cuda_toolkit_version=(
            None if compilation is None else compilation.cuda_toolkit_version
        ),
        tilesight_version=_package_version(tilesight, "tilesight"),
        tilesight_commit=git_source_commit(getattr(tilesight, "__file__", None)),
        target_kind="cuda",
        target_arch=target_arch,
        gpu_profile=gpu_profile.name,
        analysis_timestamp_utc=timestamp,
        analysis_duration_s=perf_counter() - started,
        stage_artifact_hashes={
            item.stage: dict(item.artifact_hashes) for item in stages
        },
    )
    return AdapterProfileReport(
        census=census,
        semantic_plan=semantic_plan,
        semantic_analysis=semantic_analysis,
        readiness=readiness_payload,
        numeric_results=numeric_results,
        model_performance=model_performance,
        stages=tuple(stages),
        compilation=compilation,
        device=device_info,
        calibration=selected_calibration,
        analysis_provenance=provenance,
    )


def profile_tilelang_kernel(
    kernel: Any,
    *,
    prim_func_name: str | None = None,
    specialization: dict[str, Any] | None = None,
    **profile_options: Any,
) -> AdapterProfileReport:
    """Materialize one selected TileLang kernel, then call ``profile_primfunc``."""

    from tilesight_for_tilelang.model.frontend.entry import select_primfunc

    started = perf_counter()
    timestamp = datetime.now(timezone.utc).isoformat()
    stage_progress_observer = profile_options.get("stage_progress_observer")
    entry_timer = StageTimer(
        "entry_materialization", observer=stage_progress_observer
    )
    try:
        if type(kernel).__name__ == "PrimFunc":
            materialized = kernel
        elif hasattr(kernel, "get_tir") and callable(kernel.get_tir):
            materialized = kernel.get_tir(**dict(specialization or {}))
        elif getattr(kernel, "prim_func", None) is not None:
            if specialization:
                raise ValueError(
                    "specialization cannot be applied to a materialized prim_func"
                )
            materialized = kernel.prim_func
        else:
            materialized = kernel
        prim_func, selected_name, _selection = select_primfunc(
            materialized, prim_func_name
        )
        entry_timer.finish("complete")
    except KeyboardInterrupt:
        raise
    except Exception as error:
        entry_timer.finish("failed")
        diagnostic = getattr(
            error,
            "diagnostic",
            _diagnostic(
                error,
                code=ARTIFACT_INVALID,
                boundary="adapter.kernel.materialize",
                message="TileLang kernel could not be materialized",
                stage="entry",
                category="user",
            ),
        )
        return _failed_report("entry", diagnostic, started=started, timestamp=timestamp)
    return profile_primfunc(
        prim_func,
        kernel_id=str(profile_options.pop("kernel_id", selected_name)),
        specialization=specialization,
        **profile_options,
    )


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
    source_root: str | None = None,
    cache_dir: str | None = None,
    artifact_dir: str | None = None,
    compile_options: dict[str, Any] | None = None,
    **profile_options: Any,
) -> AdapterProfileReport:
    """Resolve ``FILE:FUNCTION`` and profile the explicitly selected kernel."""

    from tilesight_for_tilelang.model.frontend.entry import resolve_kernel_entry

    started = perf_counter()
    timestamp = datetime.now(timezone.utc).isoformat()
    entry_timer = StageTimer("entry")
    try:
        if type(file) is not str or not file:
            raise ValueError("file must be a non-empty string")
        if type(function) is not str or not function:
            raise ValueError("function must be a non-empty string")
        if factory_args is not None and type(factory_args) is not dict:
            raise TypeError("factory_args must be a plain dictionary")
        if specialization is not None and type(specialization) is not dict:
            raise TypeError("specialization must be a plain dictionary")
        entry = KernelEntry(
            file=file,
            function=function,
            factory_args=dict(factory_args or {}),
            specialization=dict(specialization or {}),
            prim_func_name=prim_func,
            source_root=source_root,
        )
        resolved = resolve_kernel_entry(entry)
    except KeyboardInterrupt:
        raise
    except Exception as error:
        diagnostic = getattr(
            error,
            "diagnostic",
            _diagnostic(
                error,
                code="USER_INPUT_INVALID",
                boundary="adapter.entry.resolve",
                message="kernel entry could not be resolved",
                stage="entry",
                category="user",
            ),
        )
        return _failed_report("entry", diagnostic, started=started, timestamp=timestamp)
    entry_stage = entry_timer.finish(
        "complete",
        artifact_hashes={
            "source_file": resolved.artifact.source_file_hash,
            "prim_func": resolved.artifact.prim_func_structural_hash,
        },
    )
    report = profile_primfunc(
        resolved.prim_func,
        gpu=gpu,
        kernel_id=str(
            profile_options.pop("kernel_id", resolved.artifact.prim_func_name)
        ),
        target=target,
        ir_only=ir_only,
        device=device,
        calibration=calibration,
        cache_dir=cache_dir,
        artifact_dir=artifact_dir,
        compile_options=compile_options,
        specialization=dict(specialization or {}),
        source_ref=f"{resolved.artifact.canonical_file}:{function}",
        **profile_options,
    )
    stages = (entry_stage, *report.stages)
    provenance = report.analysis_provenance
    if provenance is not None:
        provenance = replace(
            provenance,
            entry_hash=resolved.artifact.prim_func_structural_hash,
            analysis_timestamp_utc=timestamp,
            analysis_duration_s=perf_counter() - started,
            stage_artifact_hashes={
                item.stage: dict(item.artifact_hashes) for item in stages
            },
        )
    return replace(
        report,
        stages=stages,
        entry=resolved.artifact,
        analysis_provenance=provenance,
    )


__all__ = [
    "_package_version",
    "analyze_semantic_primfunc_vnext",
    "profile",
    "profile_primfunc",
    "profile_tilelang_kernel",
]
