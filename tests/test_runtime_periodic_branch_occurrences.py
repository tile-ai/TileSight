"""CPU proofs over the captured GEMM actor and rotating-slot branches."""

from dataclasses import replace
from math import prod
from types import SimpleNamespace as NS

from tests.test_cache_projection_contracts import _real_gemm_bundle
from tilesight_for_tilelang.model.backends.tilesight.observed_occurrences import periodic_occurrences
from tilesight_for_tilelang.model.graph.partition import prove_parameterized_selectors
from tilesight_for_tilelang.model.queries.phases import PhaseFactIndex
from tilesight_for_tilelang.model.queries.semantics import SourceSemanticIndex
from tilesight_for_tilelang.model.work.source import build_source_multiplicity_ledger


def _case():
    bundle = _real_gemm_bundle()
    semantic = bundle.semantic
    # This committed capture predates quantity identities. Supply only the
    # captured zero origins and thread variable identity needed by the real
    # resolver; retain its expressions, branches, loops and selector state.
    # Canonical value facts require candidate identity too, not just thread
    # identity. Bind only lexically unique references; never guess by name.
    index = SourceSemanticIndex(semantic)
    bindings_by_expression = {}
    uses = [(o.region_id, index.values.operation_roots(o.id)) for o in semantic.operations]
    uses += [(c.region_id, (*c.token_expr_ids, *((c.condition_expr_id,) if c.condition_expr_id else ())))
             for c in semantic.controls]
    for region, roots in uses:
        for root in roots:
            for eid in index.values.value_dependencies(root):
                expression = index.expressions[eid]
                axes = [a for a in semantic.axes if expression.opcode == "var:" + a.name
                        and any(l.axis_id == a.id and l.region_id in index.ancestor_ids[region]
                                for l in semantic.loops)]
                if len(axes) == 1:
                    assert bindings_by_expression.setdefault(eid, axes[0].id) == axes[0].id
    semantic = replace(
        semantic,
        regions=tuple(
            replace(r, source=replace(r.source, details={
                **dict(r.source.details), "workload_value_schema": "1"}))
            if r.id == semantic.root_region_id else r for r in semantic.regions
        ),
        axes=tuple(replace(a, source=replace(a.source, details={
            **dict(a.source.details), "axis_min": 0})) for a in semantic.axes),
        expressions=tuple(
            replace(e, source=replace(e.source, details={
                **dict(e.source.details), "bound_axis_fact_id": bindings_by_expression[e.id]}))
            if e.id in bindings_by_expression else e for e in semantic.expressions
        ),
    )
    bundle = replace(bundle, semantic=semantic)
    ledger = build_source_multiplicity_ledger(NS(bundle=bundle, graph=bundle.resolved_schedule))
    phase_index = PhaseFactIndex.build(bundle)
    buffers = {b.id: b for b in semantic.buffers}
    loads = [a for a in semantic.accesses
             if a.access_kind == "read" and buffers[a.buffer_id].scope == "global"]
    assert len(loads) == 2
    selector = next(p for p in prove_parameterized_selectors(semantic)
                    if loads[0].id in p.source_template_access_ids)
    grid = tuple(semantic.launch.grid)
    records, bindings = [], []
    for access in loads:
        phase_id, = phase_index.direct_phase_ids_for_semantic_fact(access.id)
        records.append(NS(phase_id=phase_id, semantic_access_ids=(access.id,), request_count=prod(grid)))
        bindings.append(NS(
            phase_id=phase_id, semantic_access_ids=(access.id,),
            cache_access_name=access.id, repetitions=1, cache_events_per_phase_occurrence=1,
            semantic_placement="inner", modeled_occurrence_scope="once_per_inner_iteration",
            inner_expansion_factor_for_kernel_report=selector.periodic_iterations,
        ))
    return semantic, records, bindings, ledger, grid, selector


def _guard_access(semantic, access_id, expression_id, *, side):
    """Wrap an existing operation in a real nested conditional region."""
    operation = next(o for o in semantic.operations if access_id in o.access_ids)
    region = next(r for r in semantic.regions if r.id == operation.region_id)
    template_control = next(c for c in semantic.controls if c.kind == "conditional_branch")
    template_region = next(r for r in semantic.regions if r.id == template_control.region_id)
    guard_id, control_id = "review:guard", "review:control"
    guard = replace(template_region, id=guard_id, stable_id=guard_id,
                    parent_id=region.parent_id, child_ids=(region.id,),
                    predicate_expr_id=expression_id, control_id=control_id)
    control = replace(template_control, id=control_id, stable_id=control_id,
                      region_id=guard_id, condition_expr_id=expression_id,
                      true_region_id=region.id if side == "true" else None,
                      false_region_id=region.id if side == "false" else None)
    regions = tuple(
        replace(r, parent_id=guard_id) if r.id == region.id else
        replace(r, child_ids=tuple(guard_id if c == region.id else c for c in r.child_ids))
        if r.id == region.parent_id else r for r in semantic.regions
    )
    return replace(semantic, regions=(*regions, guard), controls=(*semantic.controls, control))


def test_captured_gemm_thread_actor_and_slot_selection_have_full_counts():
    semantic, records, bindings, ledger, grid, selector = _case()
    counts, proofs, reason = periodic_occurrences(semantic, records, bindings, ledger, grid)
    assert reason is None
    # The captured 1024-square GEMM has 64 CTAs and 16 K iterations. Its three
    # slot candidates select 6+5+5 iterations, never three copies per iteration.
    assert prod(grid) == 64 and selector.periodic_iterations == 16
    assert counts == [1024, 1024]
    assert [c.selected_iteration_count for c in selector.candidate_counts] == [6, 5, 5]
    for proof in proofs:
        source, = proof["source_proofs"]
        assert source["factor"] == 16
        branches = {b["proof"]: b for b in source["branches"]}
        assert branches["nonempty_source_thread_group"]["participating_threads"] == 128
        assert branches["one_selected_slot_per_iteration"]["iterations"] == 16


def test_nested_thread_conditions_with_empty_intersection_are_rejected():
    semantic, records, bindings, ledger, grid, _ = _case()
    actor = next(c for c in semantic.controls if c.true_region_id and c.false_region_id)
    # The load already requires actor.true (tx < 128); the nested false side
    # requires tx >= 128. Each side is nonempty alone, but no lane satisfies both.
    semantic = _guard_access(semantic, records[0].semantic_access_ids[0],
                             actor.condition_expr_id, side="false")
    counts, proofs, reason = periodic_occurrences(semantic, records, bindings, ledger, grid)
    assert counts is None and proofs == ()
    assert reason == "inactive_thread_group_in_observed_owner_set"


def test_unproved_nested_branch_does_not_inherit_the_outer_selector_proof():
    semantic, records, bindings, ledger, grid, _ = _case()
    template = semantic.expressions[0]
    unknown = replace(template, id="review:unknown", stable_id="review:unknown",
                      opcode="unknown_predicate", operand_ids=(), literal=None,
                      expression_class="compute", access_leaf_id=None, definition_id=None)
    semantic = replace(semantic, expressions=(*semantic.expressions, unknown))
    semantic = _guard_access(semantic, records[0].semantic_access_ids[0], unknown.id, side="true")
    counts, proofs, reason = periodic_occurrences(semantic, records, bindings, ledger, grid)
    assert counts is None and proofs == ()
    assert reason == "conditional_access_occurrences_unproved"
