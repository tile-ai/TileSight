"""Finite source execution classes sharing official nominal per-SM costs.

This is a bounded spatial adapter, not an application-family cost provider.
Independent multi-wave launches use a max-compute representative and official
grid composition; exact per-class composition remains single-resident/single-wave.
"""

from collections import Counter
from dataclasses import asdict, dataclass
from math import prod
from itertools import product

from tilesight_for_tilelang.contracts import content_digest


@dataclass(frozen=True)
class PartitionedPipelineCosts:
    partition: object
    independence: object
    class_costs: tuple
    spatial: dict
    periodic: None = None

    @property
    def operation_cost(self):
        return self.class_costs[0][1].operation_cost

    @property
    def memory_cost(self):
        return self.class_costs[0][1].memory_cost

    def phase_occurrence_totals(self):
        totals = Counter()
        for group, costs in self.class_costs:
            for instance in costs.projection.instances:
                if instance.workload_owner:
                    totals[instance.source_phase_id] += group.member_count
        return dict(sorted(totals.items()))

    def payload(self):
        return {
            "schema_version": "source-pipeline-class-cost/v1",
            "execution_partition": asdict(self.partition),
            "cross_cta_access_proof": asdict(self.independence),
            "source_residency": self.spatial,
            "full_grid_phase_occurrences": self.phase_occurrence_totals(),
            "classes": [
                {"class_id": group.id, "member_count": group.member_count,
                 "costs": costs.payload()}
                for group, costs in self.class_costs
            ],
            "cost_context": "shared official static full-grid cache and nominal per-SM service; no per-class bandwidth repricing",
        }


@dataclass(frozen=True)
class PartitionedPipelineSchedule:
    costs: PartitionedPipelineCosts
    class_schedules: tuple
    best_combined_ii_s: None = None
    worst_combined_ii_s: None = None
    search_complete: bool = False

    def payload(self):
        return {
            "schema_version": "source-pipeline-class-schedule/v1",
            "schedule_kind": "finite_source_order_classes",
            "execution_partition": asdict(self.costs.partition),
            "cross_cta_access_proof": asdict(self.costs.independence),
            "source_residency": self.costs.spatial,
            "full_grid_phase_occurrences": self.costs.phase_occurrence_totals(),
            "best_combined_ii_s": None, "worst_combined_ii_s": None,
            "search_complete": False,
            "classes": [
                {"class_id": group.id, "member_count": group.member_count,
                 "schedule": schedule.payload()}
                for group, schedule in self.class_schedules
            ],
        }


def bind_partitioned_pipeline_costs(
    source, loaded, *, parameter_bindings=None, buffer_shape_overrides=None,
    scalar_buffer_values=None,
):
    from tilesight_for_tilelang.model.graph.cta_execution import (
        partition_source_cta_execution,
    )
    from tilesight_for_tilelang.model.graph.cta_memory_independence import (
        prove_cta_memory_independence,
    )
    from tilesight_for_tilelang.model.graph.synchronization import (
        build_source_synchronization_plan,
    )

    from .source_pipeline_costs import _bind_official_pipeline_costs
    from .source_pipeline_grid import source_launch_residency

    partition = partition_source_cta_execution(source)
    if partition.status != "complete" or partition.work_context_status != "block_invariant_declared_work_quantities":
        raise ValueError("source_cta_partition_incomplete:" + repr((partition.unresolved, partition.work_context_unresolved)))
    arch = loaded.modules["tilesight.arch.h200_sxm"].H200_SXM().set_to_microbench()
    grid, _, residency, spatial = source_launch_residency(
        source, arch, parameter_bindings, scalar_buffer_values, buffer_shape_overrides,
    )
    cluster = (getattr(source.bundle, "device_execution", None) or source.bundle.semantic.launch).cluster
    if (prod(grid) != partition.cta_count
            or (cluster is not None and any(n != 1 for n in cluster))):
        raise ValueError("nonuniform_pipeline_requires_matching_grid_singleton_cluster")
    if residency != 1 or prod(grid) > int(arch.sm_count):
        return bind_contextual_pipeline_costs(
            source, loaded, parameter_bindings=parameter_bindings,
            buffer_shape_overrides=buffer_shape_overrides,
            scalar_buffer_values=scalar_buffer_values,
        )
    coordinates = tuple(c for group in partition.groups for c in group.member_coordinates)
    independence = prove_cta_memory_independence(source, cta_coordinates=coordinates)
    if independence.status != "complete":
        raise ValueError("nonuniform_pipeline_cross_cta_access_unproved:" + repr(independence))
    class_costs = []
    context_signature = None
    for group in partition.groups:
        # The enlarged budget is local to this explicitly bounded finite route.
        # No unbounded expansion or name-specific loop truncation is permitted.
        sync = build_source_synchronization_plan(
            source, cta_coordinates=dict(group.representative_coordinates), max_events=1_000_000,
            parameter_bindings=parameter_bindings, scalar_buffer_values=scalar_buffer_values,
        )
        costs = _bind_official_pipeline_costs(
            source, loaded, quantity_context={
                "execution_partition_digest": content_digest(partition),
                "class_id": group.id, "member_count": group.member_count,
            }, synchronization=sync, parameter_bindings=parameter_bindings,
            buffer_shape_overrides=buffer_shape_overrides, scalar_buffer_values=scalar_buffer_values,
            finite_execution_class=True,
            external_time_axes=tuple(axis for axis, _, _ in partition.constant_time_axis_bounds),
        )
        signature = content_digest((costs.source_work, costs.phase_evidence,
                                    costs.operation_cost.digest(), costs.memory_cost.digest()))
        if context_signature is not None and signature != context_signature:
            raise ValueError("nonuniform_pipeline_static_cost_context_differs")
        context_signature = signature
        class_costs.append((group, costs))
    return PartitionedPipelineCosts(partition, independence, tuple(class_costs), spatial)


def bind_contextual_pipeline_costs(
    source, loaded, *, parameter_bindings=None, buffer_shape_overrides=None,
    scalar_buffer_values=None,
):
    """Count every CTA's Work; construct and cost only the max-compute CTA."""
    from tilesight_for_tilelang.model.graph.cta_memory_independence import prove_cta_memory_independence
    from tilesight_for_tilelang.model.graph.synchronization import build_source_synchronization_plan
    from tilesight_for_tilelang.model.work.cta_census import count_source_cta_work
    from tilesight_for_tilelang.model.work.source import project_source_work
    from .source_pipeline_costs import _bind_official_pipeline_costs
    from .source_pipeline_grid import source_launch_residency

    if source.observed_inputs is not None:
        raise ValueError("contextual_pipeline_observed_inputs_not_supported")
    arch = loaded.modules["tilesight.arch.h200_sxm"].H200_SXM().set_to_microbench()
    grid, _, residency, spatial = source_launch_residency(
        source, arch, parameter_bindings, scalar_buffer_values, buffer_shape_overrides,
    )
    cluster = (getattr(source.bundle, "device_execution", None) or source.bundle.semantic.launch).cluster
    if cluster is not None and any(n != 1 for n in cluster):
        raise ValueError("nonuniform_pipeline_requires_singleton_cluster")
    domains = []
    for axis in source.bundle.semantic.axes:
        if axis.kind != "block_binding":
            continue
        start = axis.source.details.get("axis_min")
        if type(start) is not int or type(axis.extent) is not int or axis.extent <= 0:
            raise ValueError("contextual_pipeline_nonfinite_block_domain:" + axis.id)
        domains.append((axis.id, start, axis.extent))
    count = prod(n for _, _, n in domains)
    if count != prod(grid) or count > 4096:
        raise ValueError("contextual_pipeline_block_domain_does_not_match_launch")
    coordinates = tuple(tuple(sorted(zip((a for a, _, _ in domains), values)))
                        for values in product(*(range(s, s + n) for _, s, n in domains)))
    independence = prove_cta_memory_independence(source, cta_coordinates=coordinates)
    if independence.status != "complete":
        raise ValueError("nonuniform_pipeline_cross_cta_access_unproved:" + repr(independence))
    axes = tuple(sorted(a.id for a in source.bundle.semantic.axes if a.kind in {"serial", "unrolled"}))
    work = project_source_work(
        source, parameter_bindings=parameter_bindings, buffer_shape_overrides=buffer_shape_overrides,
        scalar_buffer_values=scalar_buffer_values, externally_iterated_axis_ids=axes,
        lift_periodic_axes=False,
    )
    census = count_source_cta_work(source, work=work)
    if census.status != "complete" or census.unresolved:
        raise ValueError("contextual_pipeline_work_census_incomplete:" + repr(census.unresolved))
    sync = build_source_synchronization_plan(
        source, cta_coordinates=dict(census.selected_coordinates), max_events=1_000_000,
        parameter_bindings=parameter_bindings, scalar_buffer_values=scalar_buffer_values,
    )
    return _bind_official_pipeline_costs(
        source, loaded, quantity_context={
            "cta_work_census_digest": content_digest(census),
            "cross_cta_access_proof_digest": content_digest(independence),
            "source_residency": spatial,
            "selection_policy": "maximum_compute_flops_then_coordinate",
            "grid_composition_assumption": "all grid work units use the max-compute representative Timing; official grid and resource_bound composition",
        }, synchronization=sync, parameter_bindings=parameter_bindings,
        buffer_shape_overrides=buffer_shape_overrides, scalar_buffer_values=scalar_buffer_values,
        finite_execution_class=True, external_time_axes=axes,
        prepared_work=work, representative_workload=census,
    )


def schedule_partitioned_pipeline(costs, loaded):
    from .source_pipeline_costs import schedule_official_source_pipeline

    schedules = tuple((group, schedule_official_source_pipeline(value, loaded))
                      for group, value in costs.class_costs)
    if any(schedule.costs.periodic is not None for _, schedule in schedules):
        raise ValueError("nonuniform_pipeline_class_requires_explicit_finite_schedule")
    return PartitionedPipelineSchedule(costs, schedules)


def model_partitioned_pipeline_grid(source, loaded, schedule, parameters=None,
                                    scalar_buffer_values=None, buffer_shape_overrides=None):
    from dataclasses import replace

    from .source_pipeline_grid import model_source_pipeline_grid

    # Every representative is priced at the SAME nominal full-grid context.
    # For independent one-CTA/SM work in one wave, completion is the maximum
    # of those official finite completions, not the sum or a mean of classes.
    results = tuple((group, model_source_pipeline_grid(
        source, loaded, representative, parameters, scalar_buffer_values, buffer_shape_overrides,
    )) for group, representative in schedule.class_schedules)
    group, slowest = max(results, key=lambda item: item[1].ordered_range_s[1])
    count = sum(g.member_count for g, _ in results)
    mean = sum(g.member_count * r.ordered_range_s[1] for g, r in results) / count
    maximum = slowest.ordered_range_s[1]
    evidence = {
        "execution_partition": asdict(schedule.costs.partition),
        "cross_cta_access_proof": asdict(schedule.costs.independence),
        "source_residency": schedule.costs.spatial,
        "composition": "max_independent_single_wave_cta_completion",
        "critical_class_id": group.id,
        "cta_completion_summary": {
            "cta_count": count,
            "minimum_s": min(r.ordered_range_s[1] for _, r in results),
            "maximum_s": maximum, "mean_s": mean,
            "max_over_mean_minus_one": maximum / mean - 1 if mean else 0.,
            "basis": "modeled full CTA completions; independent single-resident single wave",
        },
        "grid_summaries": (slowest.source_pipeline_evidence or {}).get("grid_summaries", []),
        "classes": [{"class_id": g.id, "member_count": g.member_count,
                     "kernel_body_s": result.ordered_range_s[1],
                     "official_grid_evidence": result.source_pipeline_evidence}
                    for g, result in results],
        "phase_timing_scope": "representative of critical execution class; every class has timings in tilesight_periodic.source_pipeline",
        "selection_policy": "finite source-order candidates; no periodic II or optimality claim",
    }
    return replace(slowest, source_pipeline_evidence=evidence,
                   assumptions=(*slowest.assumptions,
                       "different CTA execution programs share only proved per-occurrence Work and static official cost inputs",
                       "independent CTAs in one wave complete at the slowest execution class; no class-specific bandwidth repricing"))
