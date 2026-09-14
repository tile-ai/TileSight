"""Count authoritative finite instances before observed memory cost binding.

No loop counts are inferred here. Uniform CTA multiplicity is proved by the
existing source quantity guard. Explicit per-CTA inputs can cover a nonuniform
grid; compressing nonuniform classes awaits the formal partition proof API.
"""
from collections import defaultdict
from dataclasses import dataclass, replace
from itertools import product
from math import prod
from typing import Any

from tilesight_for_tilelang.contracts import content_digest
from tilesight_for_tilelang.contracts.source.occurrences import (
    SourceOccurrenceProjection, SourceOccurrenceClass, SourceAccessOccurrences,
)
from tilesight_for_tilelang.model.codec import encode_analysis_plan_bundle
from tilesight_for_tilelang.model.graph.synchronization import (
    periodic_source_context_digest, validate_synchronization_plan,
)


@dataclass(frozen=True)
class FiniteOccurrenceClassInput:
    class_id: str
    multiplicity: int
    synchronization: Any
    projection: Any
    coverage: tuple
    data_proof: Any
    source_work: Any


def _class_counts(source, item):
    sync, projection, data = item.synchronization, item.projection, item.data_proof
    validate_synchronization_plan(sync)
    if (sync.synchronization_status != "complete" or not sync.finite_expansion_complete
            or data.status != "complete" or data.unresolved):
        raise ValueError("finite_occurrence_proof_incomplete")
    if (sync.semantic_digest != content_digest(source.bundle.semantic)
            or sync.bound_schedule_digest != content_digest(source.graph)
            or projection.semantic_digest != sync.semantic_digest
            or projection.schedule_digest != sync.bound_schedule_digest
            or projection.synchronization_digest != content_digest(sync)
            or data.projection_digest != content_digest(projection)):
        raise ValueError("finite_occurrence_proof_identity_mismatch")
    nodes = {n.id: n for n in projection.instances}
    if len(nodes) != len(projection.instances):
        raise ValueError("finite_occurrence_duplicate_instance")
    owners = {n.id: n for n in projection.instances if n.workload_owner}
    phase_instances = defaultdict(set)
    for node in owners.values():
        phase_instances[node.source_phase_id].add(node.id)
    coverage = {c.phase_id: c for c in item.coverage}
    if len(coverage) != len(item.coverage) or set(coverage) != {p.id for p in source.graph.phases}:
        raise ValueError("finite_occurrence_phase_coverage_incomplete")
    if any(not ids <= set(coverage[phase].instance_ids) for phase, ids in phase_instances.items()):
        raise ValueError("finite_occurrence_owner_not_covered")
    ledger = {e.axis_fact_id: e.applied_multiplier_owner for e in item.source_work.multiplicity.entries}
    external = {axis for axis, owner in ledger.items()
                if owner in {"finite_region", "periodic_iteration", "persistent_assignment", "actor_instances"}}
    actual_axes = {axis for node in owners.values() for axis, _ in node.iteration_coordinates}
    if not actual_axes <= external:
        raise ValueError("finite_occurrence_axis_already_owned_by_work")
    if not external <= {axis for node in projection.instances for axis, _ in node.iteration_coordinates}:
        raise ValueError("finite_occurrence_external_axis_unrepresented")
    semantic = source.bundle.semantic
    operations = {o.id: o for o in semantic.operations}
    accesses = {a.id: a for a in semantic.accesses}
    buffers = {b.id: b for b in semantic.buffers}
    expected = {
        (n.id, aid) for n in owners.values() if n.source_fact_id in operations
        for aid in operations[n.source_fact_id].access_ids
        if buffers[accesses[aid].buffer_id].scope == "global"
    }
    actual = set()
    by_access = defaultdict(set)
    for access in data.accesses:
        if buffers[access.buffer_id].scope != "global":
            continue
        key = (access.instance_id, access.access_id)
        node = owners.get(access.instance_id)
        if (key in actual or key not in expected or node is None
                or access.source_phase_id != node.source_phase_id
                or access.buffer_id != accesses[access.access_id].buffer_id
                or access.actor_id != node.actor_id):
            raise ValueError("finite_occurrence_access_owner_mismatch")
        actual.add(key)
        by_access[(node.source_phase_id, access.access_id)].add(node.id)
    if actual != expected:
        raise ValueError("finite_occurrence_global_access_coverage_incomplete")
    # A phase delta will be applied to every instance of that phase, so its
    # accesses must have the same occurrence domain, not just the same count.
    if any(ids != phase_instances[phase] for (phase, _), ids in by_access.items()):
        raise ValueError("finite_occurrence_phase_access_domains_differ")
    return by_access, external


def build_source_occurrence_projection(
    source, source_work, synchronization, projection, coverage, data_proof, *, grid,
    parameter_bindings=None, buffer_shape_overrides=None, scalar_buffer_values=None,
    cta_classes=(),
):
    """Build weighted counts from complete proofs; never multiply cache factors.

    Explicit classes are (class_id, multiplicity, sync, projection, coverage,
    data, Work) FiniteOccurrenceClassInput records. Until a formal grouped-CTA
    equivalence contract is wired here, nonuniform inputs require one record
    per actual CTA; no representative silently stands for unproved members.
    """
    grid = tuple(grid)
    if not grid or any(type(n) is not int or n <= 0 for n in grid):
        raise ValueError("finite_occurrence_grid_unresolved")
    from tilesight_for_tilelang.model.work.source import resolve_source_integer_bindings, resolve_source_dimension
    semantic = source.bundle.semantic
    if semantic.launch is None:
        raise ValueError("finite_occurrence_source_launch_missing")
    values = resolve_source_integer_bindings(semantic, dict(parameter_bindings or {}), scalar_buffer_values)
    launch_grid = tuple(resolve_source_dimension(n, values) for n in semantic.launch.grid)
    if launch_grid + (1,) * (3 - len(launch_grid)) != grid + (1,) * (3 - len(grid)):
        raise ValueError("finite_occurrence_source_grid_mismatch")
    from .source_pipeline_costs import _require_uniform_time_counts
    if not cta_classes:
        uniform = _require_uniform_time_counts(source)
        classes = (FiniteOccurrenceClassInput("uniform", prod(grid), synchronization,
                    projection, tuple(coverage), data_proof, source_work),)
        partition_digest = content_digest(("uniform_source_quantity_guard", uniform, grid))
    else:
        classes = tuple(cta_classes)
        if any(type(item) is not FiniteOccurrenceClassInput for item in classes):
            raise TypeError("finite occurrence classes require typed proof inputs")
        if any(item.multiplicity != 1 for item in classes):
            # The interface retains class multiplicity, but cannot bless a
            # nonuniform class using only its representative and a count.
            _require_uniform_time_counts(source)
        block_axes = [a for a in source.bundle.semantic.axes if a.kind == "block_binding"]
        if all(item.multiplicity == 1 for item in classes):
            if any(type(a.extent) is not int or type(a.source.details.get("axis_min", 0)) is not int for a in block_axes):
                raise ValueError("finite_occurrence_cta_domain_unresolved")
            expected = set(product(*(range(a.source.details.get("axis_min", 0), a.source.details.get("axis_min", 0) + a.extent) for a in block_axes)))
            actual = [tuple(dict(item.synchronization.cta_coordinates).get(a.id) for a in block_axes) for item in classes]
            if len(set(actual)) != len(actual) or set(actual) != expected or len(actual) != prod(grid):
                raise ValueError("finite_occurrence_cta_domain_incomplete")
        partition_digest = content_digest(tuple((c.class_id, c.multiplicity, c.synchronization.cta_coordinates) for c in classes))
    clean_source = replace(source, observed_inputs=None)
    context = periodic_source_context_digest(clean_source, parameter_bindings, buffer_shape_overrides, scalar_buffer_values)
    counts, axes, evidence = {}, set(), []
    phases = {p.phase_id: content_digest(p) for p in source_work.phases}
    for item in classes:
        by_access, external = _class_counts(source, item)
        class_phases = {p.phase_id: content_digest(p) for p in item.source_work.phases}
        for phase, _ in by_access:
            if class_phases.get(phase) != phases.get(phase):
                raise ValueError("finite_occurrence_nonuniform_phase_work_context")
        counts[item.class_id] = by_access
        axes.update(external)
        evidence.append(SourceOccurrenceClass(item.class_id, item.multiplicity,
            content_digest(item.synchronization), content_digest(item.projection),
            content_digest(item.data_proof), content_digest(item.coverage)))
    keys = sorted({key for values in counts.values() for key in values})
    entries = tuple(SourceAccessOccurrences(phase, access,
        tuple((c.class_id, len(counts[c.class_id].get((phase, access), ()))) for c in classes),
        sum(c.multiplicity * len(counts[c.class_id].get((phase, access), ())) for c in classes),
        phases[phase], tuple((c.class_id, content_digest(tuple(sorted(counts[c.class_id].get((phase, access), ()))))) for c in classes))
        for phase, access in keys)
    return SourceOccurrenceProjection(content_digest(encode_analysis_plan_bundle(source.bundle)),
        context, content_digest(source_work), content_digest(source_work.multiplicity), grid,
        tuple(evidence), entries, tuple(sorted(axes)), partition_digest)
