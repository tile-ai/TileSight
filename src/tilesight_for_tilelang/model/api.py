"""Public Python/TIR-only entry into the official TileSight H200 models."""

from __future__ import annotations

import hashlib
import json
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
from tilesight_for_tilelang.model.values.analysis import WorkloadValueAnalysis, prepare_source_values
from tilesight_for_tilelang.model.graph.regions import (
    ExecutionRegionPlan,
    SourceBindingContext,
    build_execution_region_plan,
    build_source_binding_context,
)

from tilesight_for_tilelang.contracts.results.source import SOURCE_PROFILE_SCHEMA_VERSION, SourceProfileStatus


def _model_json_parameters(values: Mapping[str, Any]) -> dict[str, Any]:
    """Copy entry data into the plain JSON representation used by model contracts.

    A shallow dict copy retains KernelEntry's nested frozen mappings. Keep the
    entry immutable, and normalize once at the boundary rather than weakening
    WorkEvidence validation or stringifying unsupported values in reports.
    """
    return json.loads(canonical_json(dict(values)))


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

        return {
            "schema_version": SOURCE_PROFILE_SCHEMA_VERSION,
            "status": self.status,
            "entry": self.entry,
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


def profile_source_primfunc(
    prim_func: Any,
    *,
    kernel_id: str,
    model_parameters: Mapping[str, Any],
    specialization: Mapping[str, Any] | None = None,
    source_ref: str | None = None,
    tilesight_source_root: str | None = None,
    runtime_arguments: tuple[Any, ...] = (),
    input_values: Mapping[str, Any] | None = None,
) -> SourceTileSightProfile:
    """Profile one PrimFunc without compiling or querying a CUDA device."""

    model_parameters = _model_json_parameters(model_parameters)
    specialization = _model_json_parameters(specialization or {})
    source = build_source_dag(
        prim_func,
        kernel_id=kernel_id,
        specialization=dict(specialization or {}),
        source_ref=source_ref,
    )
    original_source = source
    binding_context = build_source_binding_context(
        source,
        scalar_parameters=model_parameters,
        runtime_arguments=runtime_arguments,
        prim_func=prim_func,
    )
    bound_parameters = dict(model_parameters)
    bound_parameters.update(binding_context.scalar_values)
    buffers = {b.id: b for b in source.bundle.semantic.buffers}
    shape_bindings = {b.buffer_fact_id: b.shape for b in binding_context.buffer_shapes}
    by_position = {b.source.details['parameter_index']: b for b in buffers.values() if 'parameter_index' in b.source.details}
    from tilesight_for_tilelang.model.values.resolver import SourceValueError
    if input_values is not None and not isinstance(input_values, Mapping):
        raise SourceValueError('SOURCE_INPUT_INVALID', 'input_values must be an object')
    for binding in binding_context.buffer_shapes:
        buffer = buffers[binding.buffer_fact_id]
        if (len(binding.shape) != len(buffer.shape) or binding.dtype != buffer.dtype
            or any(type(n) is int and n != actual for n, actual in zip(buffer.shape, binding.shape))):
            raise SourceValueError('SOURCE_INPUT_INVALID', 'runtime tensor metadata conflicts with TIR',
                                   input=buffer.name, expected_shape=buffer.shape, actual_shape=binding.shape,
                                   expected_dtype=buffer.dtype, actual_dtype=binding.dtype)
    for expression in source.bundle.semantic.expressions:
        details = expression.source.details
        if 'shape_parameter_index' not in details or 'external_symbol_name' not in details:
            continue
        buffer = by_position.get(details['shape_parameter_index'])
        if buffer is not None and buffer.id in shape_bindings:
            name = details['external_symbol_name']
            value = shape_bindings[buffer.id][details['shape_dimension']]
            if name in bound_parameters and bound_parameters[name] != value:
                raise SourceValueError('SOURCE_INPUT_INVALID', 'runtime shape conflicts with scalar binding', input=name)
            bound_parameters[name] = value
    effective_values = dict(input_values or {})
    for binding in binding_context.positional_scalars:
        label = f"runtime_argument:{binding.parameter_index}"
        while label in effective_values:
            label = "runtime:" + label
        effective_values[label] = {
            "kind": "scalar", "parameter_index": binding.parameter_index,
            "dtype": binding.dtype, "value": binding.value,
        }
    for binding in binding_context.scalar_buffer_values:
        buffer = buffers[binding.buffer_fact_id]
        value = {'kind': 'uniform_tensor', 'shape': list(buffer.shape), 'value': binding.value}
        if buffer.name in effective_values and effective_values[buffer.name] != value:
            raise SourceValueError('SOURCE_INPUT_INVALID', 'explicit input conflicts with scalar runtime argument', input=buffer.name)
        effective_values[buffer.name] = value
    source, bound_parameters, value_analysis = prepare_source_values(source, bound_parameters, effective_values)
    buffer_shape_overrides = {
        item.buffer_fact_id: item.shape for item in binding_context.buffer_shapes
    }
    scalar_buffer_values = {}  # Entry values are resolved at use sites, never globally injected.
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
        entry={
            "kernel_id": kernel_id,
            "source_ref": source_ref,
            "model_parameters": dict(model_parameters),
            "specialization": dict(specialization or {}),
        },
        source_dag=source,
        periodic=periodic,
        native=native,
        composite=composite,
        binding_context=binding_context,
        execution_region_plan=execution_region_plan,
        value_analysis=value_analysis,
        original_source_dag=original_source,
    )


def profile_source_file(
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
) -> SourceTileSightProfile:
    """Load ``FILE:FUNCTION``, call ``get_tir()``, and run the source-only path."""

    entry = KernelEntry(
        file=str(Path(file).expanduser().resolve()),
        function=function,
        factory_args=dict(factory_args),
        specialization=dict(specialization or {}),
        prim_func_name=prim_func_name,
        source_root=None if source_root is None else str(source_root),
    )
    resolved = resolve_kernel_entry(entry)
    model_parameters = _model_json_parameters(entry.factory_args)
    model_specialization = _model_json_parameters(entry.specialization)
    profile = profile_source_primfunc(
        resolved.prim_func,
        kernel_id=kernel_id or function,
        model_parameters=model_parameters,
        specialization=model_specialization,
        source_ref=resolved.artifact.canonical_file,
        tilesight_source_root=tilesight_source_root,
        input_values=input_values,
    )
    return SourceTileSightProfile(
        status=profile.status,
        entry={
            **asdict(resolved.artifact),
            "factory_args": model_parameters,
            "specialization": model_specialization,
            **({"source_root": str(Path(source_root).expanduser().resolve())} if source_root is not None else {}),
        },
        source_dag=profile.source_dag,
        periodic=profile.periodic,
        native=profile.native,
        composite=profile.composite,
        binding_context=profile.binding_context,
        execution_region_plan=profile.execution_region_plan,
        value_analysis=profile.value_analysis,
        original_source_dag=profile.original_source_dag,
    )


__all__ = [
    "SOURCE_PROFILE_SCHEMA_VERSION",
    "SourceTileSightProfile",
    "profile_source_file",
    "profile_source_primfunc",
]
