"""Bind the proved finite source pipeline to official H200 Work and Timing.

One semantic workload interpretation is shared by compute and memory binders.
This boundary does not calibrate, classify kernels, or manufacture phase costs.
"""

from collections import Counter
from dataclasses import asdict, dataclass, field
from graphlib import TopologicalSorter
from typing import Any

from tilesight_for_tilelang.contracts import content_digest
from tilesight_for_tilelang.model.backends.tilesight.memory_costs import (
    bind_source_memory_costs,
)
from tilesight_for_tilelang.model.backends.tilesight.operation_costs import (
    bind_source_operation_costs,
)
from tilesight_for_tilelang.model.backends.tilesight.source_pipeline import (
    assemble_finite_source_pipeline_dag,
    assemble_source_pipeline_dags,
    schedule_finite_source_order_candidate,
    schedule_finite_source_pipeline,
)
from tilesight_for_tilelang.model.graph.periodic_pipeline import (
    PeriodicFoldingCapabilityGap,
    fold_source_pipeline,
)
from tilesight_for_tilelang.model.graph.pipeline import (
    complete_source_phase_instances,
    project_source_event_phases,
)
from tilesight_for_tilelang.model.graph.pipeline_data import prove_source_pipeline_data
from tilesight_for_tilelang.model.graph.synchronization import (
    build_source_synchronization_plan,
)
from tilesight_for_tilelang.model.queries.semantics import SourceSemanticIndex
from tilesight_for_tilelang.model.values.resolver import WorkloadValueResolver
from tilesight_for_tilelang.model.work.source import project_source_work


class NonuniformCTAPipelineBranch(ValueError):
    """A CTA-dependent branch requires execution-class partitioning."""

    def __init__(self, control_id: str):
        self.control_id = control_id
        super().__init__(f"nonuniform_cta_pipeline_branch:{control_id}")


class ContextualCTAExecutionRequired(ValueError):
    """Temporal quantities require exact execution, never maximum replication."""

    def __init__(self, reasons):
        self.reasons = tuple(reasons)
        super().__init__("nonuniform_source_pipeline_quantity:contextual_execution_required:"
                         + ";".join(self.reasons))


@dataclass(frozen=True)
class OfficialPipelineCosts:
    synchronization: Any
    projection: Any
    coverage: tuple
    data_proof: Any
    periodic: Any
    source_work: Any
    operation_cost: Any
    memory_cost: Any
    phase_evidence: tuple
    metadata_zero_phase_ids: tuple[str, ...]
    externally_iterated_axis_ids: tuple[str, ...]
    static_cost_contexts: tuple[dict, ...]
    quantity_context: Any
    _timings: dict = field(repr=False, compare=False)
    _finite_dag: Any = field(repr=False, compare=False)
    _template_dag: Any = field(repr=False, compare=False)
    periodic_unavailable_reason: str | None = None
    source_occurrences: Any | None = None
    occurrence_binding_error: str | None = None
    representative_workload: Any | None = None
    transfer_cost_consumption: tuple[dict, ...] = ()

    def payload(self):
        return {
            "schema_version": "source-pipeline-official-cost/v1",
            **({"transfer_cost_consumption": self.transfer_cost_consumption} if self.transfer_cost_consumption else {}),
            "synchronization": self.synchronization.payload(),
            "finite_projection": asdict(self.projection),
            "phase_coverage": [asdict(c) for c in self.coverage],
            "data_proof": asdict(self.data_proof),
            "periodic_projection": None if self.periodic is None else asdict(self.periodic),
            **({"periodic_unavailable_reason": self.periodic_unavailable_reason}
               if self.periodic is None else {}),
            "source_work": asdict(self.source_work),
            "operation_cost": self.operation_cost.payload(),
            "memory_cost": self.memory_cost.payload(),
            "phase_timings": [asdict(e) for e in self.phase_evidence],
            "metadata_zero_phase_ids": self.metadata_zero_phase_ids,
            "externally_iterated_axis_ids": self.externally_iterated_axis_ids,
            "static_cost_contexts": self.static_cost_contexts,
            "quantity_context": self.quantity_context,
            **({"representative_workload": asdict(self.representative_workload)}
               if self.representative_workload is not None else {}),
            **({"source_occurrences": self.source_occurrences.payload()}
               if self.source_occurrences is not None else {}),
            **({"occurrence_binding_error": self.occurrence_binding_error}
               if self.occurrence_binding_error is not None else {}),
            "temporal_cache_scope": "official static phase cache/service inputs reused at startup, repeated windows and drain; no time-varying cache trajectory proof",
            "timing_instances": [
                {
                    "instance_id": n.id,
                    "source_phase_id": n.source_phase_id,
                    "timing": asdict(self._timings[n.id]),
                }
                for n in self.projection.instances
                if n.workload_owner
            ],
        }


@dataclass(frozen=True)
class OfficialPipelineSchedule:
    costs: OfficialPipelineCosts
    best_combined_ii_s: float | None
    worst_combined_ii_s: float | None
    search_complete: bool
    search_config: tuple
    candidates: tuple
    rejected_candidates: tuple[tuple[str, str], ...]
    source_order_candidate: dict
    _envelope: Any = field(repr=False, compare=False)

    def identity_payload(self):
        """Reference verified immutable graph/cost inputs without expanding them."""
        return {
            "schema_version": "source-pipeline-schedule-identity/v1",
            "finite_projection_digest": self.costs.data_proof.projection_digest,
            "operation_cost_digest": self.costs.operation_cost.digest(),
            "memory_cost_digest": self.costs.memory_cost.digest(),
            "phase_evidence_digest": content_digest(self.costs.phase_evidence),
            "candidate_digests": tuple((name, content_digest(result)) for name, result in self.candidates),
            "periodic_unavailable_reason": self.costs.periodic_unavailable_reason,
            "search_complete": self.search_complete,
        }

    def payload(self):
        if self.costs.periodic is None:
            return {
                "schema_version": "source-pipeline-official-schedule/v2",
                "schedule_kind": "finite_source_order_candidate",
                "costs": self.costs.payload(),
                "best_combined_ii_s": None,
                "worst_combined_ii_s": None,
                "logical_iterations_per_period": None,
                "best_logical_ii_s": None,
                "worst_logical_ii_s": None,
                "search_complete": False,
                "search_config": {},
                "finite_candidates": [
                    {"candidate": name, "result": asdict(result)}
                    for name, result in self.candidates
                ],
                "rejected_finite_candidates": self.rejected_candidates,
                "source_order_candidate": self.source_order_candidate,
                "report_schedule": self.report_schedule_payload(),
            }
        width = self.costs.periodic.logical_iterations_per_period
        return {
            "schema_version": "source-pipeline-official-schedule/v1",
            "costs": self.costs.payload(),
            "best_combined_ii_s": self.best_combined_ii_s,
            "worst_combined_ii_s": self.worst_combined_ii_s,
            "logical_iterations_per_period": width,
            "best_logical_ii_s": self.best_combined_ii_s / width,
            "worst_logical_ii_s": self.worst_combined_ii_s / width,
            "search_complete": self.search_complete,
            "search_config": dict(self.search_config),
            "best_periodic_witness": self._envelope.best.to_dict(),
            "worst_periodic_witness": self._envelope.worst.to_dict(),
            "finite_candidates": [
                {"periodic_witness": name, "result": asdict(result)}
                for name, result in self.candidates
            ],
            "rejected_finite_candidates": self.rejected_candidates,
            "source_order_candidate": self.source_order_candidate,
            "report_schedule": self.report_schedule_payload(),
        }

    def report_schedule_payload(self):
        """Serialize the already consumed template and official witness references.

        This view performs no scheduling or timing binding. Finite helper results
        do not expose starts and therefore cannot provide phase placement.
        """
        costs = self.costs
        result = {
            "schema_version": "source-pipeline-report-schedule/v1",
            "schedule_id": "source-pipeline:" + costs.data_proof.projection_digest,
            "finite_placement": {
                "status": "unavailable",
                "reason": "official_finite_result_has_no_phase_starts",
            },
        }
        if costs.periodic is None:
            return {**result, "status": "unavailable", "kind": "finite_source_order_candidate",
                    "unavailable_reason": "official_finite_result_has_no_phase_starts",
                    "identity": self.identity_payload()}
        template = costs._template_dag
        phases = {p.name: p for p in template.phases}
        prefix = "tilesight_periodic.source_pipeline"
        nodes = []
        for node in costs.periodic.nodes:
            phase = phases[node.id]
            nodes.append({
                "node_id": node.id, "source_phase_id": node.source_phase_id,
                "representative_instance_id": node.representative_instance_id,
                "actor_id": node.actor_id, "kind": node.kind, "position": node.position,
                "workload_owner": node.workload_owner, "latency_s": phase.latency,
                "resources": [{"resource": r.resource, "service_time_s": r.service_time,
                               "offset_s": r.offset} for r in phase.resources],
                "timing_source_path": prefix + ".costs.timing_instances" if node.workload_owner else None,
                "timing_source": "official_template_workload_timing" if node.workload_owner else "official_template_zero_work_endpoint",
            })
        dependencies = []
        for index, (edge, official) in enumerate(zip(costs.periodic.edges, template.dependencies, strict=True)):
            if (edge.source_id, edge.target_id, edge.iteration_distance) != (
                    official.source, official.target, official.iteration_distance):
                raise ValueError("report template dependency identity mismatch")
            dependencies.append({
                "edge_id": f"edge:{index}", "source_node_id": official.source,
                "target_node_id": official.target, "source_endpoint": edge.source_endpoint,
                "target_endpoint": "start", "iteration_distance": official.iteration_distance,
                "min_delay_s": phases[official.source].latency if official.min_delay is None else official.min_delay,
                "reason": edge.reason, "evidence_ids": edge.evidence_ids,
                "source_path": f"{prefix}.costs.periodic_projection.edges[{index}]",
            })
        return {**result, "status": "available", "kind": "periodic_template",
            "provenance": {
                "upstream_revision": costs.operation_cost.upstream_revision,
                "architecture": costs.operation_cost.architecture,
                "official_callable": "tilesight.fused_op_pipeline_wave.periodic_schedule.schedule_periodic_dag",
                "projection_digest": costs.data_proof.projection_digest,
                "template_digest": content_digest(template),
                "operation_cost_digest": costs.operation_cost.digest(),
                "memory_cost_digest": costs.memory_cost.digest(),
            },
            "period": {"unit": "combined_period",
                "logical_iterations_per_period": costs.periodic.logical_iterations_per_period,
                "verified_window_ids": costs.periodic.verified_windows,
                "coordinates": [asdict(c) for c in costs.periodic.coordinates],
                "time_scope": "local_periodic_steady_state", "finite_time_origin_s": None},
            "nodes": nodes, "dependencies": dependencies,
            "scenarios": {name: {
                "witness_path": f"{name}_periodic_witness",
                "witness_digest": content_digest(witness.to_dict()),
                "combined_ii_s": witness.ii, "search_complete": self.search_complete,
            } for name, witness in (("best", self._envelope.best), ("worst", self._envelope.worst))},
            "counts": {"template_nodes": len(nodes),
                "workload_nodes": sum(n.workload_owner for n in costs.periodic.nodes),
                "dependencies": len(dependencies),
                "boundary_instances": len(costs.periodic.boundary_instance_ids)},
        }


def source_topological_order_candidate(costs, loaded):
    """Propose (not fix) a cyclic order from one proved source window."""
    scheduler = loaded.modules["tilesight.fused_op_pipeline_wave.periodic_schedule"]
    graph = costs.projection
    predecessors = {node.id: set() for node in graph.instances}
    for edge in graph.edges:
        predecessors[edge.target_id].add(edge.source_id)
    sorter = TopologicalSorter(predecessors)
    sorter.prepare()
    order = []
    while sorter.is_active():
        ready = tuple(sorted(sorter.get_ready()))
        order.extend(ready)
        sorter.done(*ready)
    window = costs.periodic.verified_windows[0]
    mappings = {
        instance: (node, q) for instance, node, q in costs.periodic.instance_mapping
    }
    representatives = {
        node.representative_instance_id: node.id for node in costs.periodic.nodes
    }
    if any(
        mappings.get(instance) != (node, window)
        for instance, node in representatives.items()
    ):
        raise ValueError(
            "candidate representatives are not in one proved source window"
        )
    template_order = tuple(
        representatives[name] for name in order if name in representatives
    )
    phases = {p.name: p for p in costs._template_dag.phases}
    if len(template_order) != len(phases) or set(template_order) != set(phases):
        raise ValueError("source order does not cover every periodic node")
    resources = sorted({u.resource for p in phases.values() for u in p.resources})
    orders = {
        resource: tuple(
            name
            for name in template_order
            if any(u.resource == resource for u in phases[name].resources)
        )
        for resource in resources
    }
    evidence = {
        "source": "finite_source_topological_order",
        "representative_window": window,
        "finite_projection_digest": content_digest(graph),
        "topological_order_digest": content_digest(tuple(order)),
        "template_order": template_order,
        "resource_orders": orders,
        "scope": "candidate only; official dependency/token/resource feasibility still required",
    }
    return scheduler.ResourceOrderCandidate(
        orders, evidence["source"], f"window{window}"
    ), evidence


def _require_uniform_time_counts(source_dag):
    """Do not mistake a normalized maximum quantity for a uniform workload."""
    from tilesight_for_tilelang.model.codec import encode_analysis_plan_bundle

    semantic = source_dag.bundle.semantic
    index = SourceSemanticIndex(semantic)
    query = index.quantity_resolver or WorkloadValueResolver(semantic)
    context = source_dag.quantity_context
    root = index.regions[semantic.root_region_id]
    contextual = []
    time_axes = {a.id for a in semantic.axes if a.kind in {"serial", "unrolled"}}
    if context is not None:
        if context.model_digest != content_digest(
            encode_analysis_plan_bundle(source_dag.bundle)
        ):
            raise ValueError("source_pipeline_quantity_context_stale")
        for item in context.resolutions:
            if item.selection_policy not in {"exact", "inactive_region"}:
                if item.fact_id in time_axes and item.field == "extent":
                    contextual.append(f"{item.fact_id}.{item.field}")
                    continue
                raise ValueError(
                    f"nonuniform_source_pipeline_quantity:{item.fact_id}.{item.field}"
                )
    elif root.source.details.get("workload_value_schema") == "1":
        raise ValueError(
            "source_pipeline_quantity_context_missing:rebind_original_source"
        )

    # Raw source still has expression identities. Bound source quantities are
    # validated above using the original normalization record, not just ints.
    for loop in semantic.loops:
        axis = index.axes.get(loop.axis_id)
        if axis is None or axis.kind not in {"serial", "unrolled"}:
            continue
        if loop.trip_count_expr_id:
            result = query.evaluate(loop.trip_count_expr_id, loop.region_id)
            if type(result.exact) is not int:
                contextual.append(loop.id)
    if context is None:
        loops = {loop.axis_id: loop for loop in semantic.loops}
        for axis in semantic.axes:
            if type(axis.extent) is int:
                continue
            loop = loops.get(axis.id)
            expr = (
                loop.trip_count_expr_id
                if loop
                else axis.source.details.get("extent_expr_id")
            )
            region = (
                loop.region_id
                if loop
                else axis.source.details.get(
                    "quantity_region_id", semantic.root_region_id
                )
            )
            if not expr or type(query.evaluate(expr, region).exact) is not int:
                if axis.id in time_axes and expr:
                    contextual.append(f"{axis.id}.extent")
                    continue
                raise ValueError(
                    f"nonuniform_source_pipeline_quantity:{axis.id}.extent"
                )
        for access in semantic.accesses:
            refs = access.source.details.get("region_shape_expr_ids", ())
            for i, value in enumerate(access.region_shape):
                if type(value) is int:
                    continue
                expr = refs[i] if i < len(refs) else None
                owner = query.operation_by_access.get(access.id)
                region = owner.region_id if owner else semantic.root_region_id
                if not expr or type(query.evaluate(expr, region).exact) is not int:
                    raise ValueError(
                        f"nonuniform_source_pipeline_quantity:{access.id}.shape[{i}]"
                    )

    contextual.extend(c.id for c in semantic.controls if c.kind == "persistent_break")
    if contextual:
        raise ContextualCTAExecutionRequired(tuple(dict.fromkeys(contextual)))

    block_axes = {
        a.id for a in semantic.axes if (a.binding_tag or "").startswith("blockIdx.")
    }
    for control in semantic.controls:
        if control.kind != "conditional_branch" or not control.condition_expr_id:
            continue
        result = query.evaluate(control.condition_expr_id, control.region_id)
        refs = index.values.value_dependencies(control.condition_expr_id)
        axes = {
            index.expressions[r].source.details.get("bound_axis_fact_id") for r in refs
        }
        if block_axes & (axes | set(result.facts)) and result.exact is None:
            raise NonuniformCTAPipelineBranch(control.id)
    return None if context is None else context.payload()


def bind_official_pipeline_costs(
    source_dag,
    loaded,
    *,
    parameter_bindings=None,
    buffer_shape_overrides=None,
    scalar_buffer_values=None,
):
    from tilesight_for_tilelang.model.frontend.device_execution import validate_device_execution
    validate_device_execution(source_dag, parameter_bindings, buffer_shape_overrides, scalar_buffer_values)
    from tilesight_for_tilelang.model.graph.transfer_requests import unproved_transfer_requests

    gaps = unproved_transfer_requests(source_dag, parameter_bindings=parameter_bindings,
                                     scalar_buffer_values=scalar_buffer_values)
    if gaps:
        raise ValueError("; ".join(f"{reason}:{op}" for op, reason in gaps))
    try:
        quantity_context = _require_uniform_time_counts(source_dag)
    except ContextualCTAExecutionRequired:
        from .source_pipeline_classes import bind_contextual_pipeline_costs

        return bind_contextual_pipeline_costs(
            source_dag, loaded, parameter_bindings=parameter_bindings,
            buffer_shape_overrides=buffer_shape_overrides,
            scalar_buffer_values=scalar_buffer_values,
        )
    except NonuniformCTAPipelineBranch:
        from .source_pipeline_classes import bind_partitioned_pipeline_costs

        return bind_partitioned_pipeline_costs(
            source_dag, loaded, parameter_bindings=parameter_bindings,
            buffer_shape_overrides=buffer_shape_overrides,
            scalar_buffer_values=scalar_buffer_values,
        )
    return _bind_official_pipeline_costs(
        source_dag, loaded, quantity_context=quantity_context,
        parameter_bindings=parameter_bindings,
        buffer_shape_overrides=buffer_shape_overrides,
        scalar_buffer_values=scalar_buffer_values,
    )


def _validate_representative_work(source, work, census, sync, projection, axes):
    """Reconcile only the selected CTA with its actual workload occurrences."""
    context = source.quantity_context
    if (census.status != "complete" or census.unresolved
            or census.semantic_digest != content_digest(source.bundle.semantic)
            or census.bound_schedule_digest != content_digest(source.graph)
            or census.work_digest != content_digest(work)
            or census.quantity_context_digest != (None if context is None else content_digest(context.payload()))
            or tuple(axes) != census.externally_iterated_axis_ids
            or sync.cta_coordinates != census.selected_coordinates):
        raise ValueError("representative_work_input_mismatch")
    row = next((row for row in census.ctas if row.coordinates == census.selected_coordinates), None)
    if row is None:
        raise ValueError("representative_work_selected_cta_missing")
    accounted = {phase.phase_id for phase in work.phases if phase.operations}
    actual = Counter(n.source_phase_id for n in projection.instances
                     if n.workload_owner and n.source_phase_id in accounted)
    expected = dict(row.phase_counts)
    if set(expected) != accounted or any(expected[p] != actual[p] for p in accounted):
        raise ValueError("representative_work_occurrence_mismatch")


def _verify_transfer_cost_consumption(source, plan, sync, projection, memory, combined):
    """Reconcile actual cache transport and timed completion owners with choice."""
    if not plan.active:
        return ()
    accesses = {a.id: a for a in source.bundle.semantic.accesses}
    buffers = {b.id: b for b in source.bundle.semantic.buffers}
    memory_phases = {p.phase_id: p for p in memory.phases}
    dispositions = {d.semantic_access_id: d for d in memory.access_dispositions}
    instances = {n.id: n for n in projection.instances}
    records = []
    for selected in plan.active:
        actions = [a for a in sync.actions if a.source_fact_id == selected.operation_id]
        for phase_id in sorted({a.phase_id for a in actions}):
            phase = memory_phases[phase_id]
            checked_accesses = []
            for aid in selected.access_ids:
                access = accesses[aid]
                if buffers[access.buffer_id].scope != "global":
                    continue
                matches = [a for a in phase.cache_accesses if aid in a.semantic_access_ids]
                disposition = dispositions.get(aid)
                if matches:
                    if len(matches) != 1 or matches[0].transport != selected.transport:
                        raise ValueError(f"transfer_cost_transport_mismatch:{selected.operation_id}:{aid}")
                elif disposition is None or disposition.disposition not in {
                    "structural_zero", "zero_valid_region", "predicate_disabled", "unused_local_work",
                }:
                    raise ValueError(f"transfer_cost_transport_evidence_missing:{selected.operation_id}:{aid}")
                checked_accesses.append(aid)
            owned = []
            for action in (a for a in actions if a.phase_id == phase_id):
                instance = instances.get(action.id)
                if (instance is None or not instance.workload_owner or instance.source_fact_id != selected.operation_id
                        or set(instance.source_event_ids) != {action.id + ".issue", action.id + ".completion"}):
                    raise ValueError(f"transfer_cost_completion_owner_mismatch:{selected.operation_id}")
                owned.append(instance.id)
            records.append({
                "operation_id": selected.operation_id, "phase_id": phase_id,
                "selection_digest": plan.digest(), "transport": selected.transport,
                "completion_protocol": selected.completion_protocol,
                "global_access_ids": tuple(checked_accesses), "workload_instance_ids": tuple(owned),
                "memory_evidence_digest": content_digest(phase),
                "combined_timing_digest": content_digest(combined[phase_id][1]),
                "basis": "middle_ir_assumption", "official_cost_scope": "existing_bandwidth_and_resource_Timing",
            })
    return tuple(records)


def _bind_official_pipeline_costs(
    source_dag, loaded, *, quantity_context, synchronization=None,
    parameter_bindings=None, buffer_shape_overrides=None, scalar_buffer_values=None,
    finite_execution_class=False,
    external_time_axes=(),
    prepared_work=None,
    representative_workload=None,
):
    """Cost a validated uniform source or one proved execution-class member."""
    from tilesight_for_tilelang.model.backends.tilesight.periodic import (
        _combine_phase_timing,
    )

    from tilesight_for_tilelang.model.graph.transfer_requests import resolve_transfer_modeling
    transfer_modeling = resolve_transfer_modeling(source_dag, parameter_bindings=parameter_bindings,
                                                  scalar_buffer_values=scalar_buffer_values)
    sync = synchronization or build_source_synchronization_plan(source_dag,
        parameter_bindings=parameter_bindings, scalar_buffer_values=scalar_buffer_values)
    if transfer_modeling.selections and sync.transfer_modeling != transfer_modeling:
        raise ValueError("transfer_modeling_sync_cost_context_mismatch")
    projection, coverage = complete_source_phase_instances(
        source_dag, sync, project_source_event_phases(source_dag, sync)
    )
    data = prove_source_pipeline_data(source_dag, sync, projection, coverage)
    # A complete finite graph does not require an aligned periodic template.
    # Only known folding capability gaps select this explicit candidate path;
    # bad identity, missing access proof or contradictory dependencies still fail.
    periodic_reason = None
    explicit_cta_copies = (
        len(sync.actor_domains) == 1
        and sync.actor_domains[0].actor_id == "actor:generic"
        and any(a.kind in {"cp_async_submit_group", "cp_async_issue"} for a in sync.actions)
    )
    if finite_execution_class or explicit_cta_copies:
        if data.status != "complete" or data.unresolved:
            raise ValueError("finite execution class requires complete access-version proof")
        if (data.projection_digest != content_digest(projection)
                or projection.synchronization_digest != content_digest(sync)):
            raise ValueError("pipeline proof input identity mismatch")
        periodic, periodic_reason = None, (
            "explicit_full_cta_copy_wait_finite_graph" if explicit_cta_copies
            else "explicit_finite_execution_class"
        )
    else:
        try:
            periodic = fold_source_pipeline(sync, projection, data)
        except PeriodicFoldingCapabilityGap as exc:
            periodic, periodic_reason = None, exc.reason.value
    axes = tuple(
        sorted(
            {axis for n in projection.instances for axis, _ in n.iteration_coordinates}
            | set(external_time_axes)
        )
    )
    if (prepared_work is None) != (representative_workload is None):
        raise ValueError("representative_work_and_census_required_together")
    work = prepared_work if prepared_work is not None else project_source_work(
        source_dag,
        parameter_bindings=parameter_bindings,
        externally_iterated_axis_ids=axes,
        buffer_shape_overrides=buffer_shape_overrides,
        scalar_buffer_values=scalar_buffer_values,
        lift_periodic_axes=False,
    )
    if representative_workload is not None:
        _validate_representative_work(source_dag, work, representative_workload, sync, projection, axes)
    options = {
        "source_root": str(loaded.source_root),
        "source_work": work,
        "parameter_bindings": parameter_bindings,
        "buffer_shape_overrides": buffer_shape_overrides,
        "scalar_buffer_values": scalar_buffer_values,
        "lift_periodic_axes": False,
    }
    operation = bind_source_operation_costs(source_dag, **options)
    occurrences, occurrence_error = None, None
    if source_dag.observed_inputs is not None:
        from .source_occurrences import build_source_occurrence_projection
        from .source_pipeline_grid import source_launch_residency

        arch = loaded.modules["tilesight.arch.h200_sxm"].H200_SXM().set_to_microbench()
        grid, _, _, _ = source_launch_residency(
            source_dag, arch, parameter_bindings, scalar_buffer_values, buffer_shape_overrides
        )
        try:
            occurrences = build_source_occurrence_projection(
                source_dag, work, sync, projection, coverage, data, grid=grid,
                parameter_bindings=parameter_bindings,
                buffer_shape_overrides=buffer_shape_overrides,
                scalar_buffer_values=scalar_buffer_values,
            )
        except ValueError as exc:
            # Retain the established no-feedback calculation and its explicit
            # not_applied decisions when this observation cannot be normalized.
            occurrence_error = str(exc)
    memory = bind_source_memory_costs(source_dag, **options, source_occurrences=occurrences)
    combined = {
        phase.id: _combine_phase_timing(phase.id, operation, memory, loaded)
        for phase in source_dag.graph.phases
    }
    bad = [
        f"{pid}:{e.reason}"
        for pid, (e, timing) in combined.items()
        if e.status != "complete" or timing is None
    ]
    if bad:
        raise ValueError("source_pipeline_cost_incomplete:" + ";".join(bad))
    transfer_consumption = _verify_transfer_cost_consumption(
        source_dag, transfer_modeling, sync, projection, memory, combined)
    work_by_phase = {p.phase_id: p for p in work.phases}
    zero_ids = tuple(
        c.phase_id for c in coverage if c.disposition == "requires_zero_work_metadata"
    )
    for pid in zero_ids:
        timing = combined[pid][1]
        if work_by_phase[pid].operations or timing.latency != 0 or timing.resources:
            raise ValueError(f"source_pipeline_metadata_has_work:{pid}")
    timings = {
        n.id: combined[n.source_phase_id][1]
        for n in projection.instances
        if n.workload_owner
    }
    # These records identify which static official inputs each occurrence
    # reuses. They do NOT prove that real cache contents repeat each iteration.
    signature_by_node = {}
    context_by_node = {}
    nodes = {n.id: n for n in projection.instances}
    ops = {p.phase_id: p for p in operation.phases}
    mem = {p.phase_id: p for p in memory.phases}
    ownership_digest = content_digest(work.domain_ownership)
    static_by_phase = {}
    context_mapping = (periodic.instance_mapping if periodic is not None else tuple(
        (n.id, n.source_phase_id, None) for n in projection.instances if n.workload_owner
    ))
    for instance, node, _ in context_mapping:
        record = nodes[instance]
        if not record.workload_owner:
            continue
        pid = record.source_phase_id
        if pid not in static_by_phase:
            static_by_phase[pid] = {
            "source_phase_id": pid,
            "work_digest": content_digest(work_by_phase[pid]),
            "domain_ownership_digest": ownership_digest,
            "operation_evidence_digest": content_digest(ops[pid]),
            "memory_evidence_digest": content_digest(mem[pid]),
            "timing_digest": content_digest(combined[pid][1]),
            "cache_status": memory.cache_status,
            "cache_problem_digest": memory.cache_problem_digest,
            "scope": "static input identity, not proof of equal physical cache hits across iterations",
            }
        context = static_by_phase[pid]
        signature = content_digest(context)
        if signature_by_node.setdefault(node, signature) != signature:
            raise ValueError("nonuniform_periodic_workload_context")
        entry = context_by_node.setdefault(
            node, {"periodic_node_id": node, **context, "instance_ids": []}
        )
        entry["instance_ids"].append(instance)
    if periodic is None:
        finite, template = assemble_finite_source_pipeline_dag(loaded, projection, timings), None
    else:
        finite, template = assemble_source_pipeline_dags(loaded, projection, periodic, timings)
    return OfficialPipelineCosts(
        sync,
        projection,
        coverage,
        data,
        periodic,
        work,
        operation,
        memory,
        tuple(e for e, _ in combined.values()),
        zero_ids,
        axes,
        tuple(context_by_node[node] for node in sorted(context_by_node)),
        quantity_context,
        timings,
        finite,
        template,
        periodic_reason,
        occurrences,
        occurrence_error,
        representative_workload=representative_workload,
        transfer_cost_consumption=transfer_consumption,
    )


def schedule_official_source_pipeline(costs, loaded, search_config=None):
    from .source_pipeline_classes import (
        PartitionedPipelineCosts,
        schedule_partitioned_pipeline,
    )

    if isinstance(costs, PartitionedPipelineCosts):
        return schedule_partitioned_pipeline(costs, loaded)
    if costs.periodic is None:
        result = schedule_finite_source_order_candidate(
            loaded, costs._finite_dag,
            ordered_async_relations=costs.data_proof.ordered_async_relations,
        )
        evidence = {
            "source": "finite_source_topological_order",
            "finite_projection_digest": costs.data_proof.projection_digest,
            "resource_orders": dict(result.resource_orders),
            "periodic_unavailable_reason": costs.periodic_unavailable_reason,
            "scope": "one legal finite candidate; neither optimal search nor a periodic II",
        }
        return OfficialPipelineSchedule(
            costs, None, None, False, (), (("finite_source_order", result),), (), evidence, None,
        )
    scheduler = loaded.modules["tilesight.fused_op_pipeline_wave.periodic_schedule"]
    config = search_config or scheduler.SearchConfig(
        strategy="beam",
        beam_width=4,
        max_orders_per_resource=8,
        fixed_order_solver="auto",
    )
    candidate, source_order_evidence = source_topological_order_candidate(costs, loaded)
    envelope = scheduler.schedule_periodic_dag(
        costs._template_dag, config, extra_orderings=(candidate,)
    )
    # This source-defined completion boundary is not called the first output.
    window = costs.periodic.verified_windows[0]
    instance_ids = {n.id for n in costs.projection.instances if n.workload_owner}
    first = tuple(
        i
        for i, _, q in costs.periodic.instance_mapping
        if q == window and i in instance_ids
    )
    anchors = (
        ("first_complete_repeated_window", first),
        ("all_work_complete", tuple(sorted(instance_ids))),
    )
    candidates, rejected = [], []
    for name, witness in (
        ("periodic_best", envelope.best),
        ("periodic_worst", envelope.worst),
    ):
        try:
            result = schedule_finite_source_pipeline(
                loaded,
                costs._finite_dag,
                costs._template_dag,
                costs.periodic,
                witness,
                anchors,
                ordered_async_relations=costs.data_proof.ordered_async_relations,
            )
        except ValueError as exc:
            rejected.append((name, str(exc)))
        else:
            candidates.append((name, result))
    if not candidates:
        raise ValueError("no_finite_source_pipeline_candidate:" + repr(rejected))
    return OfficialPipelineSchedule(
        costs,
        envelope.best.ii,
        envelope.worst.ii,
        envelope.search_complete,
        tuple(sorted(asdict(config).items())),
        tuple(candidates),
        tuple(rejected),
        source_order_evidence,
        envelope,
    )
