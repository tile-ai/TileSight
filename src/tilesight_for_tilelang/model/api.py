"""Public Python/TIR-only entry into the official TileSight H200 models."""

from __future__ import annotations

import hashlib
import json
from time import perf_counter
from collections.abc import Mapping
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Literal

from tilesight_for_tilelang.contracts import canonical_json
from tilesight_for_tilelang.model.backends.tilesight import (
    CompositeContractEvidence,
    CompositeLatencyEvidence,
    SourceNativeLatencyProjection,
    TileSightCompositeProjection,
    TileSightPeriodicProjection,
    model_source_composite,
    model_source_native_latency,
    schedule_source_dag,
)
from tilesight_for_tilelang.model.frontend.entry import resolve_kernel_entry
from tilesight_for_tilelang.contracts.core import KernelEntry
from tilesight_for_tilelang.model.analysis import SourceDAG, build_source_dag
from tilesight_for_tilelang.model.values.analysis import WorkloadValueAnalysis
from tilesight_for_tilelang.model.graph.regions import (
    ExecutionRegionPlan,
    SourceBindingContext,
    build_execution_region_plan,
)

from tilesight_for_tilelang.contracts.results.source import SOURCE_PROFILE_SCHEMA_VERSION, SourceProfileStatus
from tilesight_for_tilelang.model.frontend.capture import capture_kernel_ir
from tilesight_for_tilelang.model.frontend.device_execution import select_device_execution


from tilesight_for_tilelang.contracts.analysis import AnalysisRequest, COMPILE_REQUEST_KEYS
from tilesight_for_tilelang.model.preparation import PreparedAnalysis, PreparedSourceAnalysis, validate_prepared_source
from tilesight_for_tilelang.model.preparation import _bind_prepared_request


def _model_json_parameters(values: Mapping[str, Any]) -> dict[str, Any]:
    """Copy entry data into the plain JSON representation used by model contracts.

    A shallow dict copy retains KernelEntry's nested frozen mappings. Keep the
    entry immutable, and normalize once at the boundary rather than weakening
    WorkEvidence validation or stringifying unsupported values in reports.
    """
    return json.loads(canonical_json(dict(values)))


def normalize_analysis_request(entry):
    """Adapt supported compiler objects before the pure request boundary."""
    from tilesight_for_tilelang.model.frontend.capture import _plain
    values = dict(entry)
    for key in COMPILE_REQUEST_KEYS:
        if key in values:
            value = values[key]
            values[key] = _plain(value.export() if hasattr(value, "export") else value)
    return AnalysisRequest.from_entry(values)


def file_request_identity(entry):
    """Compatibility projection of the sole canonical request owner."""
    return normalize_analysis_request(entry).canonical()


@dataclass(frozen=True)
class SourceTileSightProfile:
    status: SourceProfileStatus
    entry: dict[str, Any]
    source_dag: SourceDAG
    periodic: TileSightPeriodicProjection
    native: SourceNativeLatencyProjection
    composite: TileSightCompositeProjection
    binding_context: SourceBindingContext | None = None
    execution_region_plan: ExecutionRegionPlan | None = None
    value_analysis: WorkloadValueAnalysis | None = None
    original_source_dag: SourceDAG | None = None
    prepared: PreparedSourceAnalysis | None = None
    path_selection: Any | None = None

    @property
    def selected_latency(self):
        """Select a complete legal scenario, not per-resource maxima."""
        if self.native.scenario_results:
            return self.native.periodic_worst_order
        return self.native.periodic_best_order

    def payload(self) -> dict[str, Any]:
        semantic = self.source_dag.bundle.semantic
        from tilesight_for_tilelang.model.queries.values import SemanticValueIndex
        from tilesight_for_tilelang.model.queries.phases import PhaseFactIndex

        index = PhaseFactIndex.build(self.source_dag.bundle)
        memory = self.native._memory_cost
        if memory is not None and memory.digest() != self.native.memory_cost_digest:
            raise ValueError("report memory evidence differs from native consumed cost")
        report_facts = {
            "schema_version": "source-report-facts/v1",
            "memory_cost": None if memory is None else memory.payload(),
            "operations": [dict(asdict(op), phase_ids=list(index.direct_phase_ids_for_semantic_fact(op.id)))
                           for op in semantic.operations],
            "buffers": [asdict(b) for b in semantic.buffers],
            "accesses": [asdict(a) for a in semantic.accesses],
            "phases": [asdict(p) for p in self.source_dag.graph.phases],
            "dependencies": [asdict(d) for d in self.source_dag.graph.dependencies],
        }
        from tilesight_for_tilelang.model.graph.transfer_requests import report_transfer_modeling
        transfer_modeling = report_transfer_modeling(self.source_dag, self.periodic, self.native)
        if transfer_modeling is not None:
            report_facts["transfer_modeling"] = transfer_modeling

        return {
            "schema_version": SOURCE_PROFILE_SCHEMA_VERSION,
            **({"analysis_path": self.path_selection.payload()} if self.path_selection is not None else {}),
            "status": self.status,
            "entry": self.entry,
            "compiled_execution": None if self.prepared is None else self.prepared.payload(),
            "report_facts": _model_json_parameters(report_facts),
            "semantic_summary": {
                "operations": len(semantic.operations),
                "accesses": len(semantic.accesses),
                "loops": len(semantic.loops),
                "phases": self.source_dag.assessment.phase_count,
                "dependencies": self.source_dag.assessment.dependency_count,
                "carries": self.source_dag.assessment.carry_count,
                "pipeline_buffers": self.source_dag.assessment.pipeline_buffer_count,
                "periodic_regions": self.source_dag.assessment.periodic_region_count,
            },
            "source_dag": asdict(self.source_dag.assessment),
            "value_analysis": None if self.value_analysis is None else self.value_analysis.payload(),
            "original_source_dag": None if self.original_source_dag is None else asdict(self.original_source_dag.assessment),
            "source_normalization": None
            if self.source_dag.normalization is None
            else asdict(self.source_dag.normalization),
            "semantic_values": SemanticValueIndex(semantic).payload(),
            "work_observability": self.source_dag.observable_work.payload(),
            "source_binding_context": (
                None if self.binding_context is None else asdict(self.binding_context)
            ),
            "execution_region_plan": (
                None
                if self.execution_region_plan is None
                else asdict(self.execution_region_plan)
            ),
            "tilesight_periodic": self.periodic.payload(),
            "tilesight_native_latency": self.native.payload(),
            "tilesight_composite": self.composite.payload(),
            "results": {
                "periodic_ii": [
                    {
                        "annotation_id": item.annotation_id,
                        "best_s": item.best_ii_s,
                        "worst_s": item.worst_ii_s,
                        "owner": "tilesight.periodic_schedule.schedule_periodic_dag",
                    }
                    for item in self.periodic.loops
                ] + ([] if self.periodic._source_pipeline is None
                     or self.periodic._source_pipeline.costs.periodic is None else [{
                    "annotation_id": "source_pipeline",
                    "best_s": self.periodic._source_pipeline.best_combined_ii_s / self.periodic._source_pipeline.costs.periodic.logical_iterations_per_period,
                    "worst_s": self.periodic._source_pipeline.worst_combined_ii_s / self.periodic._source_pipeline.costs.periodic.logical_iterations_per_period,
                    "owner": "tilesight.periodic_schedule.schedule_periodic_dag",
                    "scope": "per logical iteration; combined period and finite boundaries in source_pipeline evidence",
                }]),
                "kernel_body_latency": {
                    "selection_policy": ('maximum_workload_scenario' if self.native.scenario_results else
                                         'finite_source_order_candidate' if self.selected_latency is not None
                                         and self.selected_latency.ii_mode == 'finite_source_order' else 'periodic_best_order'),
                    "selected_order": 'periodic_worst_order' if self.native.scenario_results else 'periodic_best_order',
                    "selected_scenario_id": max(self.native.scenario_results, key=lambda s: s.kernel_body_s).scenario_id if self.native.scenario_results else None,
                    "seconds": (
                        None
                        if self.selected_latency is None
                        else self.selected_latency.kernel_body_s
                    ),
                    "periodic_best_order_s": (
                        None
                        if self.native.periodic_best_order is None
                        else self.native.periodic_best_order.kernel_body_s
                    ),
                    "periodic_worst_order_s": (
                        None
                        if self.native.periodic_worst_order is None
                        else self.native.periodic_worst_order.kernel_body_s
                    ),
                    "ordered_range_s": self.native.ordered_range_s,
                    "owner": (
                        None
                        if self.native.periodic_best_order is None
                        else self.native.periodic_best_order.official_callable
                    ),
                    "status": self.native.status,
                    "reason": self.native.reason,
                },
            },
        }

    def digest(self) -> str:
        encoded = json.dumps(
            self.payload(),
            ensure_ascii=False,
            separators=(",", ":"),
            sort_keys=True,
        ).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()


def prepare_source_primfunc(
    prim_func: Any,
    *,
    kernel_id: str,
    model_parameters: Mapping[str, Any],
    specialization: Mapping[str, Any] | None = None,
    source_ref: str | None = None,
    tilesight_source_root: str | None = None,
    runtime_arguments: tuple[Any, ...] = (),
    input_values: Mapping[str, Any] | None = None,
    target: Any = None,
    target_host: Any = None,
    pass_configs: Mapping[str, Any] | None = None,
    compile_flags: list[str] | None = None,
    opt_level: int = 3,
    builder: Any = None,
    ir_module: Any = None,
    prim_func_name: str | None = None,
    construction_parameters: bool = False,
    scalar_parameters: Mapping[str, Any] | None = None,
    analysis_path: str | None = None,
    progress: Any = None,
) -> PreparedSourceAnalysis:
    """Capture once and prepare logical inputs; no GPU or cost invocation."""

    if analysis_path not in (None, "middle-ir", "high-ir", "auto"):
        raise ValueError("invalid analysis path")
    if analysis_path == "auto":
        return _prepare_auto_source_primfunc(prim_func, kernel_id=kernel_id,
            model_parameters=model_parameters, specialization=specialization, source_ref=source_ref,
            runtime_arguments=runtime_arguments, input_values=input_values, target=target,
            target_host=target_host, pass_configs=pass_configs, compile_flags=compile_flags,
            opt_level=opt_level, builder=builder, ir_module=ir_module, prim_func_name=prim_func_name,
            construction_parameters=construction_parameters, scalar_parameters=scalar_parameters,
            progress=progress)
    if analysis_path == "high-ir":
        return _prepare_high_source_primfunc(prim_func, kernel_id=kernel_id,
            model_parameters=model_parameters, specialization=specialization, source_ref=source_ref,
            runtime_arguments=runtime_arguments, input_values=input_values, target=target,
            target_host=target_host, pass_configs=pass_configs, compile_flags=compile_flags,
            opt_level=opt_level, builder=builder, ir_module=ir_module, prim_func_name=prim_func_name,
            construction_parameters=construction_parameters, scalar_parameters=scalar_parameters,
            progress=progress)

    model_parameters = _model_json_parameters(model_parameters)
    specialization = _model_json_parameters(specialization or {})
    capture = capture_kernel_ir(prim_func, builder=builder, ir_module=ir_module,
        prim_func_name=prim_func_name, target=target, target_host=target_host,
        pass_configs=pass_configs, compile_flags=compile_flags, opt_level=opt_level,
        progress=progress)
    prim_func = capture.middle_prim_func
    if progress:
        progress("semantic_graph")
    source = build_source_dag(
        prim_func,
        kernel_id=kernel_id,
        target_arch=json.loads(capture.compile_identity_json)["target"]["arch"],
        specialization=dict(specialization or {}),
        source_ref=source_ref,
    )
    from .input_preparation import prepare_source_inputs
    inputs = prepare_source_inputs(source, prim_func,
        model_parameters=model_parameters, scalar_parameters=scalar_parameters,
        construction_parameters=construction_parameters, runtime_arguments=runtime_arguments,
        input_values=input_values, progress=progress)
    source, original_source = inputs.source_dag, inputs.original_source_dag
    binding_context, value_analysis = inputs.binding_context, inputs.value_analysis
    bound_parameters, buffer_shape_overrides = inputs.parameters, inputs.buffer_shapes
    effective_values, binding_sources = inputs.input_values, inputs.binding_sources
    explicit = inputs.explicit_scalar_parameters
    selection, environment = select_device_execution(capture, source, bound_parameters, buffer_shape_overrides)
    from tilesight_for_tilelang.model.analysis import assess_source_dag
    bundle = replace(source.bundle, device_execution=environment, execution_selection=selection)
    source = replace(source, bundle=bundle, assessment=assess_source_dag(bundle))
    # The prepared logical facts have not changed; the complete bundle identity
    # now additionally includes the same-lowering environment. Bind the already
    # computed quantity analysis to that final bundle, without re-preparing Work.
    value_analysis = replace(value_analysis, model_digest=source.assessment.bundle_digest)
    source = replace(source, quantity_context=value_analysis)
    prepared = PreparedSourceAnalysis(source, original_source, binding_context, value_analysis,
        bound_parameters, buffer_shape_overrides,
        {"kernel_id": kernel_id, "source_ref": source_ref, "model_parameters": model_parameters,
         "specialization": specialization}, capture, model_parameters, _model_json_parameters(effective_values),
         has_live_runtime_arguments=bool(runtime_arguments), binding_sources=binding_sources, builder=builder)
    from tilesight_for_tilelang.model.frontend.capture import _plain
    request = AnalysisRequest.for_primfunc(kernel_id=kernel_id,
        scalar_parameters={**model_parameters, **explicit}, specialization=specialization,
        input_values=_model_json_parameters(input_values or {}),
        analysis_path=analysis_path,
        compile_request={key: _plain(value.export() if hasattr(value, "export") else value)
            for key, value in dict(target=target, target_host=target_host, pass_configs=pass_configs,
                                   compile_flags=compile_flags, opt_level=opt_level).items()})
    return _bind_prepared_request(prepared, request)


def _prepare_high_source_primfunc(prim_func, *, kernel_id, model_parameters,
                                specialization=None, source_ref=None, runtime_arguments=(),
                                input_values=None, target=None, target_host=None, pass_configs=None,
                                compile_flags=None, opt_level=3, builder=None, ir_module=None,
                                prim_func_name=None, construction_parameters=False,
                                scalar_parameters=None, progress=None, source_snapshot=None):
    """Prepare source intent only; never invoke capture or target lowering."""
    from .frontend.source_snapshot import snapshot_source_ir
    from .frontend.high_ir import prepare_high_ir_source
    from .input_preparation import prepare_source_inputs
    from .frontend.capture import _plain

    if type(opt_level) is not int or opt_level != 3:
        raise ValueError("analysis request requires opt_level=3")
    model_parameters = _model_json_parameters(model_parameters)
    specialization = _model_json_parameters(specialization or {})
    # Validate JSON request data before resolving the source. No compiler is
    # needed to describe the requested target/options or input metadata.
    request = AnalysisRequest.for_primfunc(kernel_id=kernel_id,
        scalar_parameters={**model_parameters, **_model_json_parameters(scalar_parameters or {})},
        specialization=specialization, input_values=_model_json_parameters(input_values or {}),
        analysis_path="high-ir", compile_request={key: _plain(value.export() if hasattr(value, "export") else value)
            for key, value in dict(target=target, target_host=target_host, pass_configs=pass_configs,
                                   compile_flags=compile_flags, opt_level=opt_level).items()})
    snapshot = source_snapshot if source_snapshot is not None else snapshot_source_ir(
        prim_func, target=target, builder=builder, ir_module=ir_module, prim_func_name=prim_func_name)
    if progress:
        progress("semantic_graph")
    source = prepare_high_ir_source(snapshot, kernel_id=kernel_id,
        specialization=specialization, source_ref=source_ref)
    inputs = prepare_source_inputs(source, snapshot.source_prim_func,
        model_parameters=model_parameters, scalar_parameters=scalar_parameters,
        construction_parameters=construction_parameters, runtime_arguments=runtime_arguments,
        input_values=input_values, progress=progress)
    prepared = PreparedSourceAnalysis(inputs.source_dag, inputs.original_source_dag,
        inputs.binding_context, inputs.value_analysis, inputs.parameters, inputs.buffer_shapes,
        {"kernel_id": kernel_id, "source_ref": source_ref, "model_parameters": model_parameters,
         "specialization": specialization}, None, model_parameters, inputs.input_values,
        has_live_runtime_arguments=bool(runtime_arguments), binding_sources=inputs.binding_sources,
        builder=builder, source_snapshot=snapshot)
    return _bind_prepared_request(prepared, request)


def _prepare_auto_source_primfunc(prim_func, **options):
    """Keep an isolated source before the one middle-IR compilation attempt."""
    from .frontend.source_snapshot import snapshot_source_ir
    from .frontend.capture import _plain
    from .routing import PreparedAnalysisCandidates, exception_attempt, AnalysisPathError
    from tilesight_for_tilelang.contracts.analysis_path import AnalysisPathSelection

    if options.get("runtime_arguments"):
        raise ValueError("auto analysis requires explicit JSON input metadata, not live runtime_arguments")
    if options.get("input_values") is not None and not isinstance(options["input_values"], Mapping):
        from .values.resolver import SourceValueError
        raise SourceValueError("SOURCE_INPUT_INVALID", "input_values must be an object")
    request = AnalysisRequest.for_primfunc(kernel_id=options["kernel_id"],
        scalar_parameters={**_model_json_parameters(options["model_parameters"]),
                           **_model_json_parameters(options.get("scalar_parameters") or {})},
        specialization=_model_json_parameters(options.get("specialization") or {}),
        input_values=_model_json_parameters(options.get("input_values") or {}), analysis_path="auto",
        compile_request={key: _plain(value.export() if hasattr(value, "export") else value)
                         for key in COMPILE_REQUEST_KEYS for value in (options.get(key),)})
    # Pending fallback may run after the caller has mutated its dictionaries.
    # Preserve one input/config description, then give each attempt a separate
    # plain JSON copy. Neither caller nor middle preparation can change high's
    # inputs while its immutable AnalysisRequest still describes the old ones.
    input_keys = ("model_parameters", "specialization", "scalar_parameters", "input_values")
    frozen_inputs = canonical_json({key: _model_json_parameters(options.get(key) or {}) for key in input_keys})
    options = {key: value for key, value in options.items() if key not in (*input_keys, *COMPILE_REQUEST_KEYS)}

    def candidate_options():
        compile_request = request.payload()
        return {**options, **json.loads(frozen_inputs),
                **{key: compile_request[key] for key in COMPILE_REQUEST_KEYS}}

    initial_options = candidate_options()
    snapshot = snapshot_source_ir(prim_func, target=initial_options.get("target"), builder=options.get("builder"),
        ir_module=options.get("ir_module"), prim_func_name=options.get("prim_func_name"))
    middle = failure = None
    started = perf_counter()
    try:
        middle = prepare_source_primfunc(prim_func, **initial_options, analysis_path="middle-ir")
        middle = _bind_prepared_request(middle, request)
    except Exception as error:
        failure = exception_attempt("middle-ir", "prepare", error, perf_counter() - started)
        if not failure.permits_fallback:
            raise AnalysisPathError(AnalysisPathSelection("auto", None, (failure,))) from error

    def prepare_high():
        snapshot.verify()
        prepared = _prepare_high_source_primfunc(snapshot.source_prim_func,
            **candidate_options(), source_snapshot=snapshot)
        return _bind_prepared_request(prepared, request)

    return PreparedAnalysisCandidates(request, snapshot, prepare_high, middle, failure)


def profile_prepared_source(prepared: PreparedSourceAnalysis, *, tilesight_source_root=None, progress=None):
    """Resolve pending selection once; explicit paths retain their prepared facts."""
    from .routing import PreparedAnalysisCandidates, profile_candidates, record_explicit_profile
    if isinstance(prepared, PreparedAnalysisCandidates):
        return profile_candidates(prepared, lambda candidate: _profile_prepared_source_once(
            candidate, tilesight_source_root=tilesight_source_root, progress=progress))
    started = perf_counter()
    profile = _profile_prepared_source_once(prepared, tilesight_source_root=tilesight_source_root, progress=progress)
    return record_explicit_profile(profile, perf_counter() - started)


def _profile_prepared_source_once(prepared: PreparedSourceAnalysis, *, tilesight_source_root=None, progress=None):
    """Cost the exact prepared analysis used by manifests and joint execution."""
    validate_prepared_source(prepared)
    source, bound_parameters = prepared.source_dag, prepared.parameters
    buffer_shape_overrides = prepared.buffer_shapes
    scalar_buffer_values = {}
    model_parameters = prepared.model_parameters
    if progress:
        progress("tilesight_native")
    periodic = schedule_source_dag(
        source,
        source_root=tilesight_source_root,
        parameter_bindings=bound_parameters,
        buffer_shape_overrides=buffer_shape_overrides,
        scalar_buffer_values=scalar_buffer_values,
    )
    execution_region_plan = build_execution_region_plan(
        source,
        parameter_bindings=bound_parameters,
        scalar_buffer_values=scalar_buffer_values,
        lift_periodic_axes=periodic.status == "complete",
    )
    native = model_source_native_latency(
        source,
        source_root=tilesight_source_root,
        parameter_bindings=bound_parameters,
        buffer_shape_overrides=buffer_shape_overrides,
        scalar_buffer_values=scalar_buffer_values,
        periodic_projection=periodic,
        execution_region_plan=execution_region_plan,
    )
    execution_region_plan = (
        native.effective_execution_region_plan or execution_region_plan
    )
    try:
        composite = model_source_composite(
            source,
            source_root=tilesight_source_root,
            model_parameters=model_parameters,
        )
    except Exception as error:  # noqa: BLE001 - comparison-only third-party boundary
        contract = CompositeContractEvidence(
            "comparison.unavailable",
            False,
            (),
            (),
            (),
            reason=str(error),
        )
        composite = TileSightCompositeProjection(
            native.upstream_revision,
            native.architecture,
            "unsupported",
            CompositeLatencyEvidence(
                "comparison.unavailable",
                "unsupported",
                contract,
                (),
                reason=str(error),
            ),
        )
    if source.assessment.status != "complete":
        status = "semantic_incomplete"
    elif native.status != "complete":
        status = "projection_unsupported"
    else:
        status = "complete"
    return SourceTileSightProfile(
        status=status,
        entry=prepared.entry,
        source_dag=source,
        periodic=periodic,
        native=native,
        composite=composite,
        binding_context=prepared.binding_context,
        execution_region_plan=execution_region_plan,
        value_analysis=prepared.value_analysis,
        original_source_dag=prepared.original_source_dag,
        prepared=prepared,
    )


def prepare_source_file(
    file: str | Path,
    *,
    function: str,
    factory_args: Mapping[str, Any],
    specialization: Mapping[str, Any] | None = None,
    prim_func_name: str | None = None,
    kernel_id: str | None = None,
    source_root: str | Path | None = None,
    tilesight_source_root: str | None = None,
    input_values: Mapping[str, Any] | None = None,
    scalar_parameters: Mapping[str, Any] | None = None,
    target: Any = None,
    target_host: Any = None,
    pass_configs: Mapping[str, Any] | None = None,
    compile_flags: list[str] | None = None,
    opt_level: int = 3,
    runtime_arguments: tuple[Any, ...] = (),
    analysis_path: str | None = None,
    progress: Any = None,
) -> PreparedSourceAnalysis:
    """Normalize a request, then delegate to the single preparation path."""
    request = normalize_analysis_request(dict(file=file, function=function, factory_args=factory_args,
        specialization=specialization, prim_func_name=prim_func_name, kernel_id=kernel_id,
        source_root=source_root, input_values=input_values, scalar_parameters=scalar_parameters,
        target=target, target_host=target_host, pass_configs=pass_configs,
        compile_flags=compile_flags, opt_level=opt_level,
        **({"analysis_path": analysis_path} if analysis_path is not None else {})))
    return prepare_analysis(request, runtime_arguments=runtime_arguments, progress=progress,
                            tilesight_source_root=tilesight_source_root)


def prepare_analysis(request: AnalysisRequest, *, runtime_arguments=(), progress=None, tilesight_source_root=None):
    """Execute one canonical file request; manifests never enter this body."""
    if not isinstance(request, AnalysisRequest):
        raise TypeError("prepare_analysis requires an AnalysisRequest")
    values = request.file_kwargs()
    entry = KernelEntry(**{key: values[key] for key in
        ("file", "function", "factory_args", "specialization", "prim_func_name", "source_root")})
    resolved = resolve_kernel_entry(entry)
    model_parameters = _model_json_parameters(entry.factory_args)
    model_specialization = _model_json_parameters(entry.specialization)
    prepared = prepare_source_primfunc(
        resolved.prim_func, kernel_id=values["kernel_id"], model_parameters=model_parameters,
        specialization=model_specialization, source_ref=resolved.artifact.canonical_file,
        tilesight_source_root=tilesight_source_root, input_values=values["input_values"],
        scalar_parameters=values["scalar_parameters"], runtime_arguments=runtime_arguments,
        builder=resolved.builder, ir_module=resolved.ir_module,
        prim_func_name=resolved.artifact.prim_func_name,
        **{key: values[key] for key in COMPILE_REQUEST_KEYS},
        construction_parameters=True, progress=progress,
        **({"analysis_path": values["analysis_path"]} if "analysis_path" in values else {}))
    entry_info = {
        **asdict(resolved.artifact), "factory_args": model_parameters, "specialization": model_specialization,
        **({"source_root": values["source_root"]} if values["source_root"] is not None else {}),
    }
    from .routing import PreparedAnalysisCandidates
    if isinstance(prepared, PreparedAnalysisCandidates):
        original_factory = prepared.prepare_high

        def prepare_high():
            return _bind_prepared_request(original_factory(), request, entry=entry_info)

        middle = (None if prepared.middle_prepared is None else
                  _bind_prepared_request(prepared.middle_prepared, request, entry=entry_info))
        return replace(prepared, request=request, middle_prepared=middle, prepare_high=prepare_high)
    return _bind_prepared_request(prepared, request, entry=entry_info)


def profile_source_primfunc(prim_func: Any, *, kernel_id: str, model_parameters: Mapping[str, Any],
                          tilesight_source_root=None, **kwargs) -> SourceTileSightProfile:
    prepared = prepare_source_primfunc(prim_func, kernel_id=kernel_id, model_parameters=model_parameters, **kwargs)
    return profile_prepared_source(prepared, tilesight_source_root=tilesight_source_root, progress=kwargs.get("progress"))


def profile_source_file(file: str | Path, *, function: str, factory_args: Mapping[str, Any],
                        tilesight_source_root=None, **kwargs) -> SourceTileSightProfile:
    prepared = prepare_source_file(file, function=function, factory_args=factory_args, **kwargs)
    return profile_prepared_source(prepared, tilesight_source_root=tilesight_source_root, progress=kwargs.get("progress"))


# Preserve discoverable public keyword contracts while the wrappers share one
# implementation with the preparation boundary.
from inspect import signature as _signature
profile_source_file.__signature__ = _signature(prepare_source_file).replace(return_annotation=SourceTileSightProfile)
profile_source_primfunc.__signature__ = _signature(prepare_source_primfunc).replace(return_annotation=SourceTileSightProfile)


__all__ = [
    "AnalysisRequest", "PreparedAnalysis", "prepare_analysis", "normalize_analysis_request",
    "SOURCE_PROFILE_SCHEMA_VERSION",
    "SourceTileSightProfile",
    "profile_source_file",
    "profile_source_primfunc",
    "prepare_source_file",
    "prepare_source_primfunc",
    "profile_prepared_source",
    "PreparedSourceAnalysis",
]
