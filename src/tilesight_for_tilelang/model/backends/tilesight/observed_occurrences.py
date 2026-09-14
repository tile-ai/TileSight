"""Prove full-kernel occurrences for observed traffic, not cache slice requests.

Cache evidence describes one temporal slice. This adapter reuses its placement
contract and the source multiplicity ledger; it does not change cache modeling
or add another workload/loop interpreter.
"""

from itertools import product
from math import prod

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
