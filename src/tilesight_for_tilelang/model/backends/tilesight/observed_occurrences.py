"""Prove full-kernel occurrences for observed traffic, not cache slice requests.

Cache evidence describes one temporal slice. This adapter reuses its placement
contract and the source multiplicity ledger; it does not change cache modeling
or add another workload/loop interpreter.
"""

from itertools import product
from math import prod

from tilesight_for_tilelang.contracts import content_digest
from tilesight_for_tilelang.contracts.source.occurrences import (
    SourceOccurrenceProjection,
)
from tilesight_for_tilelang.model.graph.access_relations import AccessUseIndex
from tilesight_for_tilelang.model.graph.partition import (
    prove_parameterized_selectors,
    prove_thread_coordinates,
)
from tilesight_for_tilelang.model.queries.semantics import SourceSemanticIndex


def periodic_occurrences(semantic, records, bindings, ledger, grid):
    """Return counts/proofs, or one explicit rejection before allocating bytes."""
    def rejected(reason):
        return None, (), reason

    if grid is None:
        return rejected("periodic_observed_grid_missing")
    base = prod(grid)
    index, uses = SourceSemanticIndex(semantic), AccessUseIndex(semantic)
    owners = {e.axis_fact_id: e.applied_multiplier_owner for e in ledger.entries}
    selectors = {p.control_fact_id: p for p in prove_parameterized_selectors(semantic)}
    thread_axes = tuple(a for a in semantic.axes if (a.binding_tag or "").startswith("threadIdx"))
    resolver = index.quantity_resolver
    thread_universe = None
    if thread_axes and all(type(a.extent) is int and a.extent > 0
                           and type(a.source.details.get("axis_min")) is int for a in thread_axes):
        if prod(a.extent for a in thread_axes) <= 4096:
            thread_universe = set(product(*(range(a.source.details["axis_min"],
                                                  a.source.details["axis_min"] + a.extent)
                                            for a in thread_axes)))

    def factor_for(access_id, region_id):
        predicate = index.accesses[access_id].predicate_expr_id
        if predicate is not None:
            truth = index.condition_truth(predicate, {}, region_id)
            if truth is not True:
                return None, "access_predicate_occurrences_unproved"
        loops, factor = [], 1
        for loop in semantic.loops:
            if not index.descendant(region_id, loop.region_id):
                continue
            if loop.axis_id in uses.loop_bound_axis_ids(access_id):
                continue
            if owners.get(loop.axis_id) != "periodic_iteration":
                continue  # Work owns its own axes; CTA and slot counts are not time.
            count = loop.trip_count
            if type(count) is not int and resolver is not None and loop.trip_count_expr_id:
                count = resolver.evaluate(loop.trip_count_expr_id, loop.region_id).exact
            if type(count) is not int or count <= 0:
                return None, "periodic_trip_count_not_exact"
            loops.append({"loop_id": loop.id, "axis_id": loop.axis_id, "iterations": count,
                          "owner": "periodic_iteration"})
            factor *= count
        branch_proofs, participants = [], thread_universe
        for control in semantic.controls:
            if control.kind != "conditional_branch":
                continue
            side = index.branch_side(region_id, control)
            if side is None:
                continue
            truth = index.condition_truth(control.condition_expr_id, {}, control.region_id)
            if truth is not None:
                if truth != (side == "true"):
                    return None, "inactive_access_in_observed_owner_set"
                branch_proofs.append({"control_id": control.id, "proof": "constant", "side": side})
                continue
            selector = selectors.get(control.id)
            if selector is not None and side == "true" and access_id in selector.source_template_access_ids:
                counts = [l["iterations"] for l in loops if l["loop_id"] == selector.periodic_loop_id]
                if (counts != [selector.periodic_iterations]
                        or selector.total_selected_iteration_count != selector.periodic_iterations
                        or owners.get(selector.candidate_axis_id) != "predicate"):
                    return None, "selector_occurrence_domain_mismatch"
                branch_proofs.append({"control_id": control.id, "proof": "one_selected_slot_per_iteration",
                                      "side": side, "iterations": selector.total_selected_iteration_count})
                continue
            coords = (prove_thread_coordinates(thread_axes, control.condition_expr_id, control.region_id, resolver)
                      if resolver is not None and thread_universe is not None else None)
            if coords is None:
                return None, "conditional_access_occurrences_unproved"
            selected = set(coords) if side == "true" else thread_universe - set(coords)
            participants = participants.intersection(selected)
            if not participants:
                return None, "inactive_thread_group_in_observed_owner_set"
            branch_proofs.append({"control_id": control.id, "proof": "nonempty_source_thread_group",
                                  "side": side, "participating_threads": len(participants)})
        return {"factor": factor, "loops": loops, "branches": branch_proofs}, None

    counts, proofs, phase_counts = [], [], {}
    for record in records:
        candidates = [b for b in bindings if b.phase_id == record.phase_id
                      and set(b.semantic_access_ids) == set(record.semantic_access_ids)]
        if len(candidates) != 1:
            return rejected("periodic_cache_binding_missing_or_ambiguous")
        binding = candidates[0]
        if (binding.repetitions != 1 or binding.cache_events_per_phase_occurrence != 1
                or record.request_count != base):
            return rejected("cache_slice_is_not_one_request_per_cta")
        factor = binding.inner_expansion_factor_for_kernel_report
        expected_scope = "once_per_inner_iteration" if binding.semantic_placement == "inner" else "once_per_outer_tile"
        if binding.modeled_occurrence_scope != expected_scope or (expected_scope == "once_per_outer_tile" and factor != 1):
            return rejected("cache_occurrence_scope_mismatch")
        source_proofs = []
        for access_id in record.semantic_access_ids:
            regions = uses.regions(access_id)
            if not regions:
                return rejected("cache_access_source_region_missing")
            for region in regions:
                proof, reason = factor_for(access_id, region)
                if reason:
                    return rejected(reason)
                if proof["factor"] != factor:
                    return rejected("cache_and_source_occurrence_factor_mismatch")
                source_proofs.append({"access_id": access_id, "region_id": region, **proof})
        count = base * factor
        if record.phase_id in phase_counts and phase_counts[record.phase_id] != count:
            return rejected("phase_access_occurrence_domains_differ")
        phase_counts[record.phase_id] = count
        counts.append(count)
        proofs.append({"raw_cache_request_count": record.request_count, "base_cta_count": base,
                       "temporal_factor": factor, "full_kernel_occurrences": count,
                       "cache_access_name": binding.cache_access_name,
                       "modeled_occurrence_scope": binding.modeled_occurrence_scope,
                       "semantic_placement": binding.semantic_placement, "source_proofs": source_proofs})
    return counts, tuple(proofs), None


def _finite_slice_payload(record, binding, phase, phase_access_ids):
    """Identify one global Work payload, without interpreting time or addresses.

    Work footprints do not carry access IDs. A singleton global owner and a
    singleton global footprint, with explicit source evidence, make the mapping
    unique. Multiple accesses/operations or unresolved shapes need a stronger
    mapping contract; never guess from equal byte counts or footprint position.
    """
    if (len(record.semantic_access_ids) != 1 or phase is None
            or phase_access_ids != set(record.semantic_access_ids)):
        return None, "finite_cache_payload_source_mapping_unproved"
    access_id = record.semantic_access_ids[0]
    candidates = []
    for operation in phase.operations:
        facet = operation.access
        if facet.value is None:
            return None, "finite_cache_payload_source_mapping_unproved"
        if "global" not in facet.value.access_scopes:
            continue
        if (operation.operation_id not in phase.operation_ids
                or facet.status != "complete" or facet.value.unproved_access_ids
                or any(e.proof_kind != "exact" for e in facet.evidence)):
            return None, "finite_cache_payload_source_mapping_unproved"
        footprints = [f for f in facet.value.access_footprints if f[1] == "global"]
        if (len(footprints) != 1 or not any(
                access_id in e.semantic_fact_ids and operation.operation_id in e.operation_ids
                for e in facet.evidence)):
            return None, "finite_cache_payload_source_mapping_unproved"
        candidates.append((operation, footprints[0]))
    if len(candidates) != 1:
        return None, "finite_cache_payload_source_mapping_unproved"
    operation, footprint = candidates[0]
    payload = footprint[3]
    if (type(payload) is not int or payload < 0
            or any(type(getattr(item, "payload_bytes_per_request", None)) not in {int, float}
                   or item.payload_bytes_per_request != payload for item in (record, binding))):
        return None, "finite_cache_payload_work_mismatch"
    return {"access_id": access_id, "operation_id": operation.operation_id,
            "global_access_footprint": footprint, "payload_bytes_per_request": payload,
            "phase_work_digest": content_digest(phase),
            "access_work_digest": content_digest(operation.access),
            "mapping": "singleton global owner and exact source Work footprint"}, None


def finite_occurrences(records, bindings, source_work, projection, grid, *, source_digest, context_digest):
    """Reconcile proved finite counts with the immutable cache slice contract."""
    def rejected(reason):
        return None, (), reason
    if type(projection) is not SourceOccurrenceProjection:
        return rejected("finite_occurrence_contract_required")
    if (projection.source_digest != source_digest or projection.context_digest != context_digest
            or projection.source_work_digest != content_digest(source_work)
            or projection.multiplicity_digest != content_digest(source_work.multiplicity)):
        return rejected("finite_occurrence_context_mismatch")
    if grid is None or prod(grid) != prod(projection.grid) or tuple(grid) + (1,) * (3 - len(grid)) != projection.grid + (1,) * (3 - len(projection.grid)):
        return rejected("finite_occurrence_grid_mismatch")
    owners = {(a.phase_id, a.access_id): a for a in projection.accesses}
    phases = {p.phase_id: content_digest(p) for p in source_work.phases}
    phase_work = {p.phase_id: p for p in source_work.phases}
    phase_access_ids = {}
    for item in projection.accesses:
        phase_access_ids.setdefault(item.phase_id, set()).add(item.access_id)
    counts, proofs, phase_counts = [], [], {}
    for record in records:
        entries = [owners.get((record.phase_id, aid)) for aid in record.semantic_access_ids]
        if not entries or any(item is None for item in entries):
            return rejected("finite_occurrence_access_owner_missing")
        if any(item.phase_work_digest != phases.get(record.phase_id) for item in entries):
            return rejected("finite_occurrence_phase_work_context_mismatch")
        signatures = {(item.kernel_count, item.class_counts, item.instance_domain_digests) for item in entries}
        if len(signatures) != 1:
            return rejected("finite_occurrence_phase_access_domains_differ")
        entry = entries[0]
        if record.phase_id in phase_counts and phase_counts[record.phase_id] != signatures:
            return rejected("finite_occurrence_phase_access_domains_differ")
        phase_counts[record.phase_id] = signatures
        streaming = record.transport.startswith("source_no_reuse")
        candidates = [b for b in bindings if b.phase_id == record.phase_id
                      and set(b.semantic_access_ids) == set(record.semantic_access_ids)]
        binding_proof = {"scope": "finite Work occurrence; explicit source no-reuse streaming"}
        if not streaming:
            if len(candidates) != 1:
                return rejected("finite_cache_binding_missing_or_ambiguous")
            binding = candidates[0]
            if (binding.repetitions != 1 or binding.cache_events_per_phase_occurrence != 1
                    or record.request_count != prod(grid)):
                return rejected("cache_slice_is_not_one_request_per_cta")
            expected_scope = "once_per_inner_iteration" if binding.semantic_placement == "inner" else "once_per_outer_tile"
            factor = binding.inner_expansion_factor_for_kernel_report
            if (binding.semantic_placement not in {"inner", "pre_loop", "post_loop"}
                    or binding.modeled_occurrence_scope != expected_scope
                    or type(factor) is not int or factor <= 0
                    or expected_scope == "once_per_outer_tile" and factor != 1):
                return rejected("cache_occurrence_scope_mismatch")
            payload_proof, reason = _finite_slice_payload(
                record, binding, phase_work.get(record.phase_id), phase_access_ids.get(record.phase_id, set()))
            if reason:
                return rejected(reason)
            binding_proof = {"cache_access_name": binding.cache_access_name,
                "semantic_placement": binding.semantic_placement, "modeled_occurrence_scope": binding.modeled_occurrence_scope,
                "cache_report_expansion_factor": factor, "cache_events_per_phase_occurrence": 1,
                "slice_payload_proof": payload_proof,
                "factor_application": "cache slice report metadata only; not multiplied again"}
        counts.append(entry.kernel_count)
        proofs.append({"owner": "finite_workload_instances", "full_kernel_occurrences": entry.kernel_count,
            "class_counts": entry.class_counts, "class_multiplicities": tuple((c.class_id, c.multiplicity) for c in projection.classes),
            "instance_domain_digests": entry.instance_domain_digests,
            "occurrence_projection_digest": content_digest(projection),
            "raw_cache_request_count": record.request_count, **binding_proof})
    return counts, tuple(proofs), None
