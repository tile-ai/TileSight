from dataclasses import replace

import pytest

from tests.test_cache_projection_contracts import _real_gemm_bundle
from tilesight_for_tilelang.model.graph.partition import prove_parameterized_selectors
from tilesight_for_tilelang.model.graph.periodic_grouping import (
    assess_selector_groups, joint_selector_candidates,
)
from tilesight_for_tilelang.model.graph.periodic_projector import project_periodic_regions


def split_selector_fragments(semantic):
    """Distribute one guard over its ordered children, preserving all operations."""
    regions = {r.id: r for r in semantic.regions}
    controls = {c.id: c for c in semantic.controls}
    for proof in prove_parameterized_selectors(semantic):
        control = controls[proof.control_fact_id]
        branch = regions[control.region_id]
        arm = regions[control.true_region_id]
        body = regions[arm.child_ids[0]]
        assert body.kind == "sequence"
        parent = regions[branch.parent_id]
        branches = []
        for i, child in enumerate(body.child_ids):
            bid = branch.id if i == 0 else f"{branch.id}.fragment{i}"
            aid = arm.id if i == 0 else f"{arm.id}.fragment{i}"
            cid = control.id if i == 0 else f"{control.id}.fragment{i}"
            regions[bid] = replace(branch, id=bid, stable_id=bid, child_ids=(aid,), control_id=cid)
            regions[aid] = replace(arm, id=aid, stable_id=aid, parent_id=bid, child_ids=(child,))
            regions[child] = replace(regions[child], parent_id=aid)
            controls[cid] = replace(control, id=cid, stable_id=cid, region_id=bid, true_region_id=aid)
            branches.append(bid)
        regions[parent.id] = replace(parent, child_ids=tuple(
            x for child in parent.child_ids for x in (branches if child == branch.id else (child,))))
        del regions[body.id]
    return replace(semantic, regions=tuple(regions.values()), controls=tuple(controls.values()))


def test_split_guard_keeps_all_templates_operations_evidence_and_loop_identity():
    bundle = _real_gemm_bundle()
    original = bundle.semantic
    split = split_selector_fragments(original)
    before, after = assess_selector_groups(original), assess_selector_groups(split)
    assert not before.rejected and not after.rejected
    assert [g.loop_id for g in before.groups] == [g.loop_id for g in after.groups]
    assert len(joint_selector_candidates(split, after)) == 1
    assert sum(len(g.members) for g in after.groups) > 2
    assert split.operations == original.operations and split.accesses == original.accesses
    for old, new in zip(before.groups, after.groups):
        assert {o for p in old.members for o in p.source_template_operation_ids} == {
            o for p in new.members for o in p.source_template_operation_ids}
        assert set(old.evidence_ids) <= set(new.evidence_ids)
    projected = project_periodic_regions(replace(bundle, semantic=split), bundle.resolved_schedule.phases)
    assert len(projected.annotations) == 1
    annotation = projected.annotations[0]
    assert annotation.semantic_loop_ids == tuple(g.loop_id for g in after.groups)
    assert set(annotation.selection_evidence_ids) == {e for g in after.groups for e in g.evidence_ids}
    assert not projected.unresolved_loop_ids
    from types import SimpleNamespace
    from tilesight_for_tilelang.model.work.source import build_source_multiplicity_ledger
    def work_items(value):
        ledger = build_source_multiplicity_ledger(SimpleNamespace(bundle=value, graph=value.resolved_schedule))
        return tuple((e.axis_fact_id, e.extent, e.applied_multiplier_owner) for e in ledger.entries)
    split_bundle = replace(bundle, semantic=split)
    assert work_items(bundle) == work_items(split_bundle)


@pytest.mark.parametrize("opcode", ["ne", "lt"])
def test_rejected_sibling_condition_cannot_disappear(opcode):
    bundle = _real_gemm_bundle()
    semantic = split_selector_fragments(bundle.semantic)
    proof = prove_parameterized_selectors(semantic)[1]
    expression = next(e for e in semantic.expressions if e.id == proof.selector_expr_id)
    changed = replace(expression, id="test:condition", stable_id="test:condition", opcode=opcode)
    semantic = replace(semantic, expressions=(*semantic.expressions, changed), controls=tuple(
        replace(c, condition_expr_id=changed.id) if c.id == proof.control_fact_id else c
        for c in semantic.controls))
    result = assess_selector_groups(semantic)
    assert any(loop == proof.periodic_loop_id for loop, _ in result.rejected)
    assert not joint_selector_candidates(semantic, result)
    projection = project_periodic_regions(replace(bundle, semantic=semantic), bundle.resolved_schedule.phases)
    assert proof.periodic_loop_id in projection.unresolved_loop_ids


def test_state_update_between_fragments_is_not_one_selector_epoch():
    semantic = split_selector_fragments(_real_gemm_bundle().semantic)
    proof = prove_parameterized_selectors(semantic)[0]
    carry = next(c for c in semantic.carries if c.id == proof.state_carry_id)
    update = next(o for o in semantic.operations if carry.source_write_access_ids[0] in o.access_ids)
    regions = {r.id: r for r in semantic.regions}
    old = regions[update.region_id]
    candidate = next(l for l in semantic.loops if l.axis_id == proof.candidate_axis_id)
    parent = regions[candidate.region_id]
    regions[old.parent_id] = replace(regions[old.parent_id], child_ids=tuple(
        x for x in regions[old.parent_id].child_ids if x != old.id))
    regions[parent.id] = replace(parent, child_ids=(parent.child_ids[0], old.id, *parent.child_ids[1:]))
    regions[old.id] = replace(old, parent_id=parent.id)
    semantic = replace(semantic, regions=tuple(regions.values()))
    result = assess_selector_groups(semantic)
    assert result.rejected and not joint_selector_candidates(semantic, result)


def test_all_state_writes_are_checked_not_only_carry_list():
    semantic = _real_gemm_bundle().semantic
    proof = prove_parameterized_selectors(semantic)[0]
    carry = next(c for c in semantic.carries if c.id == proof.state_carry_id)
    access = next(a for a in semantic.accesses if a.id == carry.source_write_access_ids[0])
    operation = next(o for o in semantic.operations if access.id in o.access_ids)
    extra = replace(access, id="test:extra-write", stable_id="test:extra-write")
    semantic = replace(semantic, accesses=(*semantic.accesses, extra), operations=tuple(
        replace(o, access_ids=(*o.access_ids, extra.id)) if o.id == operation.id else o
        for o in semantic.operations))
    assert any(lid == proof.periodic_loop_id for lid, _ in assess_selector_groups(semantic).rejected)


def test_equal_slot_counts_do_not_prove_equal_initial_epochs():
    semantic = _real_gemm_bundle().semantic
    proof = prove_parameterized_selectors(semantic)[1]
    carry = next(c for c in semantic.carries if c.id == proof.state_carry_id)
    init = next(a for a in semantic.accesses if a.buffer_id == carry.state_buffer_id
                and a.access_kind == "write" and a.id not in carry.source_write_access_ids)
    value = next(e for e in semantic.expressions if e.id == init.value_root_id)
    replacement = replace(value, id="test:initial", stable_id="test:initial", literal=proof.stages)
    semantic = replace(semantic, expressions=(*semantic.expressions, replacement), accesses=tuple(
        replace(a, value_root_id=replacement.id) if a.id == init.id else a for a in semantic.accesses))
    result = assess_selector_groups(semantic)
    assert len(result.groups) == 2 and not result.rejected
    assert not joint_selector_candidates(semantic, result)


def test_canonical_axis_rename_does_not_change_selector_proofs():
    from tests.test_runtime_periodic_branch_occurrences import _case
    semantic = _case()[0]
    proofs = prove_parameterized_selectors(semantic)
    renamed = replace(semantic, axes=tuple(replace(a, name="renamed_" + a.id) for a in semantic.axes),
        expressions=tuple(replace(e, opcode="var:display_only") if e.opcode.startswith("var:")
                          and e.source.details.get("bound_axis_fact_id") else e for e in semantic.expressions))
    assert proofs == prove_parameterized_selectors(renamed)


def test_new_extractor_missing_candidate_identity_never_falls_back_to_name():
    from tests.test_runtime_periodic_branch_occurrences import _case
    semantic = _case()[0]
    candidate_ids = {p.candidate_axis_id for p in prove_parameterized_selectors(semantic)}
    semantic = replace(semantic, regions=tuple(
        replace(r, source=replace(r.source, extractor_version="2"))
        if r.id == semantic.root_region_id else r for r in semantic.regions),
        expressions=tuple(replace(e, source=replace(e.source, details={
            k:v for k,v in e.source.details.items() if k != "bound_axis_fact_id"}))
            if e.source.details.get("bound_axis_fact_id") in candidate_ids else e
            for e in semantic.expressions))
    assert not prove_parameterized_selectors(semantic)
    assert len(assess_selector_groups(semantic).rejected) == 2


def test_same_trip_count_without_shared_exchange_is_not_a_joint_candidate():
    semantic = _real_gemm_bundle().semantic
    semantic = replace(semantic, buffers=tuple(replace(b, scope="global")
        if b.scope in {"shared", "dynamic_shared"} else b for b in semantic.buffers))
    result = assess_selector_groups(semantic)
    assert not joint_selector_candidates(semantic, result)
    assert result.rejected  # The remaining successful templates cannot authorize a partner.


def test_offset_modulo_is_not_the_direct_carried_state_selector():
    semantic = _real_gemm_bundle().semantic
    proof = prove_parameterized_selectors(semantic)[0]
    modulo = next(e for e in semantic.expressions if e.id == proof.evidence_ids[-1])
    one = replace(modulo, id="test:one", stable_id="test:one", opcode="intimm", operand_ids=(),
                  expression_class="literal", literal=1)
    offset = replace(modulo, id="test:offset", stable_id="test:offset", opcode="add",
                     operand_ids=(modulo.operand_ids[0], one.id))
    semantic = replace(semantic, expressions=tuple(
        replace(e, operand_ids=(offset.id, e.operand_ids[1])) if e.id == modulo.id else e
        for e in semantic.expressions) + (one, offset))
    assert any(lid == proof.periodic_loop_id for lid, _ in assess_selector_groups(semantic).rejected)


@pytest.mark.parametrize("entry", ["periodic", "native"])
def test_both_backend_entries_reject_failed_authorization_even_with_external_projection(monkeypatch, entry):
    from types import SimpleNamespace
    from tilesight_for_tilelang.model.analysis import SourceDAG, assess_source_dag, assess_periodic_readiness
    from tilesight_for_tilelang.model.backends.tilesight import native, periodic
    from tilesight_for_tilelang.model.frontend import device_execution
    from tilesight_for_tilelang.model.graph import selector_authorization
    bundle = _real_gemm_bundle()
    source = SourceDAG(bundle, assess_source_dag(bundle), assess_periodic_readiness(bundle), None, None)
    monkeypatch.setattr(device_execution, "validate_device_execution", lambda *a, **k: None)
    monkeypatch.setattr(native, "load_official_tilesight", lambda *a, **k: SimpleNamespace(revision="test"))
    monkeypatch.setattr(periodic, "load_official_tilesight", lambda *a, **k: SimpleNamespace(revision="test"))
    received = []
    def fail(actual, **context):
        received.append((actual, context))
        raise ValueError("selector_test_authorization_failed")
    monkeypatch.setattr(selector_authorization, "authorize_joint_selectors", fail)
    kwargs = dict(parameter_bindings={"external": 2}, buffer_shape_overrides={"buf": (8,)}, scalar_buffer_values={"s": 1})
    if entry == "native":
        result = native.model_source_native_latency(source, periodic_projection=SimpleNamespace(status="complete"), **kwargs)
        reason = result.reason
    else:
        result = periodic.schedule_source_dag(source, **kwargs)
        reason = result._source_pipeline_error
    assert result.status == "unsupported" and "selector_test_authorization_failed" in reason
    assert received == [(source, kwargs)]
