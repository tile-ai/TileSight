"""Private local.var exclusion, without admitting new reaching-store rules."""
from dataclasses import replace

import pytest

from tests.test_source_dependency_closure import branches, residue_fixture
from tilesight_for_tilelang.model.graph.access_relations import AccessRelationIndex


@pytest.mark.parametrize("details", [
    {}, {"allocation_origin": "local_allocation"},
    {"allocation_origin": "parameter", "storage_identity": "private"},
    {"allocation_origin": "local_allocation", "storage_identity": ""},
    {"allocation_origin": "local_allocation", "storage_identity": 1},
])
def test_unproved_private_scalar_is_not_excluded(details):
    semantic = branches("scalar_state")
    buffer = semantic.buffers[0]
    semantic = replace(semantic, buffers=(replace(
        buffer, source=replace(buffer.source, details=details)),))
    assert AccessRelationIndex(semantic).compare("yes", "no").relation != "disjoint"


@pytest.mark.parametrize("alias_scope", ["shared", "scalar_state", "unknown"])
def test_scalar_alias_prevents_new_exclusion(alias_scope):
    semantic = branches("scalar_state")
    alias = replace(semantic.buffers[0], id="alias", stable_id="alias", scope=alias_scope)
    semantic = replace(semantic, buffers=(*semantic.buffers, alias))
    assert AccessRelationIndex(semantic).compare("yes", "no").relation != "disjoint"


@pytest.mark.parametrize("extent,minimum,expected", [(1, 0, "disjoint"),
    (2, 0, "may_overlap"), (1, "k", "may_overlap")])
def test_scalar_exclusion_still_requires_invariant_condition(extent, minimum, expected):
    semantic = branches("scalar_state", extent=extent, minimum=minimum, tag=None)
    assert AccessRelationIndex(semantic).compare("yes", "no").relation == expected


def test_scalar_reaching_store_scope_is_not_expanded():
    semantic = branches("scalar_state")
    index = AccessRelationIndex(semantic)
    bid = semantic.buffers[0].id
    assert index.proofs._private_for_exclusion(bid)
    assert not index.proofs._private(bid)
    load = replace(semantic.accesses[0], access_kind="read")
    assert index.proofs._reaching_store(load, index.uses.regions(load.id)[0]) is None


def test_scalar_same_arm_is_not_excluded():
    semantic = branches("scalar_state")
    index = AccessRelationIndex(semantic)
    left, right = semantic.accesses
    region = index.uses.regions(left.id)[0]
    assert not index.proofs.private_exclusion(left, right, region, region)


def test_otherwise_proved_reaching_store_remains_local_only():
    semantic = residue_fixture(store=True).semantic()
    assert AccessRelationIndex(semantic).compare("left", "right").relation == "disjoint"
    changed = replace(semantic, buffers=tuple(
        replace(b, scope="scalar_state") if b.id == "private" else b
        for b in semantic.buffers))
    assert AccessRelationIndex(changed).compare("left", "right").relation == "unknown"


def test_data_loaded_guard_does_not_prove_private_exclusion():
    semantic = branches("scalar_state")
    access = replace(semantic.accesses[0], id="guard-load", access_kind="read",
        value_root_id=None)
    semantic = replace(semantic, accesses=(*semantic.accesses, access),
        expressions=tuple(replace(e, opcode="buffer.load", expression_class="load", operand_ids=(),
            access_leaf_id=access.id) if e.id == "axis-value" else e
            for e in semantic.expressions))
    index = AccessRelationIndex(semantic)
    left, right = semantic.accesses[:2]
    assert not index.proofs.private_exclusion(left, right,
        index.uses.regions(left.id)[0], index.uses.regions(right.id)[0])


def test_real_local_var_extracts_private_scalar_without_erasing_operations():
    pytest.importorskip("tilelang")
    from tilelang import language as T
    from tilesight_for_tilelang.model.frontend.semantic import analyze_semantic_primfunc_vnext

    @T.prim_func
    def kernel():
        with T.Kernel(1, threads=256):
            state = T.alloc_var("int32")
            tx = T.get_thread_binding()
            if tx < 128:
                state = 1
            else:
                state = 2

    _, _, bundle = analyze_semantic_primfunc_vnext(
        kernel, kernel_id="private-scalar", target_arch="sm_90a")
    semantic = bundle.semantic
    scalar = next(b for b in semantic.buffers if b.name == "state")
    assert scalar.scope == "scalar_state"
    assert scalar.source.details["allocation_origin"] == "local_allocation"
    writes = [a for a in semantic.accesses if a.buffer_id == scalar.id]
    assert len(writes) == 2
    assert len(semantic.operations) == 2
    relation = AccessRelationIndex(semantic).compare(writes[0].id, writes[1].id)
    assert relation.relation == "disjoint"
    assert relation.reason == "private_invariant_opposite_branches"
    assert scalar.id in relation.evidence_ids
