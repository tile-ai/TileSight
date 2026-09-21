"""Call-free guard equality only qualifies private scalar reaching stores."""
from dataclasses import replace

import pytest

from tests.test_workload_values import fixture
from tilesight_for_tilelang.model.graph.access_relations import AccessRelationIndex
from tilesight_for_tilelang.vnext_schema import (
    ControlFact, PrimitiveCallOccurrence, SemanticAxisFact, VariableDefinitionFact,
)


def guarded():
    f = fixture()
    f.controls = []
    f.buffers.append(replace(
        f.buffers[0], id="private", stable_id="private", scope="local",
        source=replace(f.source, details={"allocation_origin": "local_allocation",
                                          "storage_identity": "private-storage"}),
    ))
    f.axes.append(SemanticAxisFact(
        "axis", "axis", f.source, f.occurrence, "pid", 132, "block_binding",
        binding_tag="blockIdx.x",
    ))
    for side in ("s", "l"):
        f.expr(side+"axis", "var:pid", details={"bound_axis_fact_id": "axis"})
        f.expr(side+"limit", "intimm", literal=8)
        f.expr(side+"guard", "lt", (side+"axis", side+"limit"))
        f.expressions[-1] = replace(f.expressions[-1], dtype="bool")
    for name, value in (("zero", 0), ("scale", 128), ("half", 64)):
        f.expr(name, "intimm", literal=value)
    f.expr("arbitrary", "var:unknown")
    f.expr("aligned", "mul", ("arbitrary", "scale"))
    for side in ("s", "l"):
        f.region(side+"branch", kind="branch")
        f.region(side+"yes", side+"branch", "branch")
        f.region(side+"no", side+"branch", "branch")
        f.controls.append(ControlFact(
            side+"if", side+"if", f.source, f.occurrence, "conditional_branch",
            side+"branch", condition_expr_id=side+"guard",
            true_region_id=side+"yes", false_region_id=side+"no",
        ))
        if side == "s":
            f.memory("store", f.region("store", "syes"), "write", "zero", "aligned")
        else:
            f.memory("load", f.region("load", "lyes"), "read", "zero")
        f.accesses[-1] = replace(f.accesses[-1], buffer_id="private")
    f.expr("offset", "add", ("value:load", "half"))
    for name, root in (("left", "value:load"), ("right", "offset")):
        f.memory(name, f.region(name, "lyes"), "write", root, "zero")
        f.accesses[-1] = replace(f.accesses[-1], region_shape=(64,))
    return f


def semantic(f, **changes):
    return replace(f.semantic(), controls=tuple(f.controls), **changes)


def change_expr(f, eid, **changes):
    index = next(i for i, e in enumerate(f.expressions) if e.id == eid)
    f.expressions[index] = replace(f.expressions[index], **changes)


def proof(f, **changes):
    return AccessRelationIndex(semantic(f, **changes)).proofs


def relation(f, **changes):
    return AccessRelationIndex(semantic(f, **changes)).compare("left", "right")


def test_independent_guards_prove_residue_and_preserve_both_sources():
    f = guarded()
    p = proof(f)
    evidence = p._guard_coverage("store", "load")
    assert {"sif", "lif", "sguard", "lguard", "saxis", "laxis", "axis"} <= set(evidence)
    result = relation(f)
    assert result.relation == "disjoint"
    assert result.reason == "integer_residue_rectangles"
    assert set(evidence) | {"store", "load"} <= set(result.evidence_ids)
    assert result.comparison_scope == "same_cta_unaligned_iterations"


def test_original_same_control_path_does_not_require_new_supported_domain():
    f = guarded()
    f.controls[1] = replace(f.controls[1], id="sif", condition_expr_id="sguard")
    change_expr(f, "sguard", expression_class="unknown")
    assert proof(f)._guard_coverage("store", "load", budget=0) == ()
    assert relation(f).relation == "disjoint"


@pytest.mark.parametrize("mutation", ["different_bound", "different_arm", "different_axis", "temporal_axis"])
def test_guard_mismatch_remains_unproved(mutation):
    f = guarded()
    if mutation == "different_bound":
        change_expr(f, "llimit", literal=9)
    elif mutation == "different_arm":
        f.controls[1] = replace(f.controls[1], true_region_id="lno", false_region_id="lyes")
    elif mutation == "different_axis":
        f.axes.append(replace(f.axes[0], id="other-axis"))
        change_expr(f, "laxis", source=replace(f.source, details={"bound_axis_fact_id": "other-axis"}))
    else:
        f.axes[0] = replace(f.axes[0], kind="serial", binding_tag=None, extent=1)
    assert proof(f)._guard_coverage("store", "load") is None
    assert relation(f).relation == "unknown"


@pytest.mark.parametrize("identity, expected", [
    ({"parameter_index": 1}, True),
    ({"parameter_index": 2}, False),
    ({"shape_parameter_index": 1, "shape_dimension": 0}, False),
    ({"external_symbol_name": "same_name"}, False),
])
def test_external_input_identity_uses_central_key_not_display_name(identity, expected):
    f = guarded()
    change_expr(f, "saxis", source=replace(f.source, details={"parameter_index": 1}), opcode="var:same_name")
    change_expr(f, "laxis", source=replace(f.source, details=identity), opcode="var:same_name")
    assert (proof(f)._guard_coverage("store", "load") is not None) == expected


@pytest.mark.parametrize("dtype", ["float32", "int32x4", "uint1", "int128"])
def test_all_operand_types_are_checked_even_under_bool_root(dtype):
    f = guarded()
    change_expr(f, "saxis", dtype=dtype)
    change_expr(f, "laxis", dtype=dtype)
    assert proof(f)._guard_coverage("store", "load") is None


def test_actual_literal_type_distinguishes_true_and_one():
    f = guarded()
    change_expr(f, "slimit", literal=True)
    change_expr(f, "llimit", literal=1)
    assert proof(f)._guard_coverage("store", "load") is None


@pytest.mark.parametrize("effect,resolution", [("pure_arithmetic", "exact"), ("control", "exact"), ("opaque", "opaque")])
def test_call_result_rejected_even_when_opcode_mimics_native_pure_math(effect, resolution):
    f = guarded()
    calls = tuple(PrimitiveCallOccurrence(
        "call:"+side, "call:"+side, f.source, f.occurrence,
        "test.surface" if resolution == "exact" else None, "test.call", "test.call",
        result_expr_ids=(side+"guard",), effect_set=(effect,), resolution=resolution,
    ) for side in ("s", "l"))
    assert proof(f, calls=calls)._guard_coverage("store", "load") is None


def test_same_expression_id_does_not_bypass_new_supported_domain():
    f = guarded()
    f.controls[1] = replace(f.controls[1], condition_expr_id="sguard")
    change_expr(f, "sguard", access_leaf_id="load", expression_class="load")
    assert proof(f)._guard_coverage("store", "load") is None


def define_guard(f, side, value):
    f.definitions.append(VariableDefinitionFact(
        side+"definition", side+"definition", f.source, f.occurrence, "same_name", "bind",
        value, "op:store", "store", None,
    ))
    f.expr(side+"ref", "var:same_name", (value,), definition=side+"definition")
    f.expressions[-1] = replace(f.expressions[-1], dtype="bool")
    index = 0 if side == "s" else 1
    f.controls[index] = replace(f.controls[index], condition_expr_id=side+"ref")


def test_pure_bind_chain_is_followed_and_both_definitions_are_evidence():
    f = guarded()
    for side in ("s", "l"):
        define_guard(f, side, side+"guard")
    result = relation(f)
    assert result.relation == "disjoint"
    assert {"sdefinition", "ldefinition", "sref", "lref"} <= set(result.evidence_ids)


def test_rebinding_same_name_to_different_value_rejects_equivalence():
    f = guarded()
    change_expr(f, "llimit", literal=9)
    for side in ("s", "l"):
        define_guard(f, side, side+"guard")
    assert proof(f)._guard_coverage("store", "load") is None


def test_definition_cycles_and_missing_definitions_are_unproved():
    f = guarded()
    define_guard(f, "s", "sref")
    with pytest.raises(ValueError, match="unresolved expression node"):
        proof(f)
    f = guarded()
    define_guard(f, "s", "missing-value")
    # The shared value index rejects a missing reference before guard matching.
    with pytest.raises(KeyError, match="missing-value"):
        proof(f)


def test_load_may_have_additional_unsupported_guard():
    f = guarded()
    f.expr("extra", "unknown")
    f.controls.append(ControlFact(
        "extra-if", "extra-if", f.source, f.occurrence, "conditional_branch", "lbranch",
        condition_expr_id="extra", true_region_id="lyes",
    ))
    assert relation(f).relation == "disjoint"


def test_compact_shared_dag_budget_does_not_expand_tree():
    f = guarded()
    for side in ("s", "l"):
        previous = side+"guard"
        for i in range(40):
            current = f"{side}shared{i}"
            f.expr(current, "and", (previous, previous))
            f.expressions[-1] = replace(f.expressions[-1], dtype="bool")
            previous = current
        f.controls[0 if side == "s" else 1] = replace(
            f.controls[0 if side == "s" else 1], condition_expr_id=previous,
        )
    p = proof(f)
    assert p._guard_coverage("store", "load", budget=90) is not None
    assert p._guard_coverage("store", "load", budget=80) is None


@pytest.mark.parametrize("mutation", [
    "alias", "shared", "scalar_state", "allocation", "different_element", "symbolic_element",
    "store_predicate", "load_predicate", "atomic", "after_load", "loop_context", "nonunique_owner",
])
def test_other_reaching_store_preconditions_remain_required(mutation):
    f = guarded()
    if mutation == "alias":
        f.buffers.append(replace(f.buffers[-1], id="alias"))
    elif mutation in {"shared", "scalar_state"}:
        f.buffers[-1] = replace(f.buffers[-1], scope=mutation)
    elif mutation == "allocation":
        f.buffers[-1] = replace(f.buffers[-1], source=replace(f.source, details={"storage_identity":"private-storage"}))
    elif mutation == "different_element":
        f.accesses[0] = replace(f.accesses[0], index_root_ids=("half",))
    elif mutation == "symbolic_element":
        f.accesses[0] = replace(f.accesses[0], index_root_ids=("arbitrary",))
    elif mutation == "store_predicate":
        f.accesses[0] = replace(f.accesses[0], predicate_expr_id="sguard")
    elif mutation == "load_predicate":
        f.accesses[1] = replace(f.accesses[1], predicate_expr_id="lguard")
    elif mutation == "atomic":
        f.accesses[0] = replace(f.accesses[0], access_kind="atomic")
    elif mutation == "after_load":
        f.regions[0] = replace(f.regions[0], child_ids=tuple(reversed(f.regions[0].child_ids)))
    elif mutation == "loop_context":
        index = next(i for i,r in enumerate(f.regions) if r.id=="sbranch")
        f.regions[index] = replace(f.regions[index], kind="loop")
    else:
        f.operations.append(replace(f.operations[0], id="second-owner", region_id="load"))
    assert relation(f).relation == "unknown"


@pytest.mark.parametrize("kind,predicate", [("write", "sguard"), ("atomic", None), ("unknown", None)])
def test_intervening_possible_writer_cannot_be_ignored(kind, predicate):
    f = guarded()
    f.memory("interfering", f.region("interfering"), kind, "zero", "zero")
    f.accesses[-1] = replace(f.accesses[-1], buffer_id="private", predicate_expr_id=predicate)
    f.regions[0] = replace(f.regions[0], child_ids=("sbranch", "interfering", "lbranch"))
    assert relation(f).relation == "unknown"


def test_guard_equality_does_not_create_shared_storage_exclusion():
    f = guarded()
    f.buffers[0] = replace(f.buffers[0], scope="shared")
    change_expr(f,"half",literal=0)
    p = proof(f)
    assert p._guard_coverage("store", "load") is not None
    left,right = p.index.accesses["left"],p.index.accesses["right"]
    assert p.private_exclusion(left,right,"left","right") == ()
    assert relation(f).relation != "disjoint"


@pytest.mark.parametrize("opcode", ["native_unregistered", "tirx.lt", "shift_left"])
def test_unlisted_native_opcode_is_not_assumed_equivalent(opcode):
    f = guarded()
    change_expr(f,"sguard",opcode=opcode)
    change_expr(f,"lguard",opcode=opcode)
    assert proof(f)._guard_coverage("store","load") is None


@pytest.mark.parametrize("effect", ["memory_write", "atomic", "opaque"])
def test_unaccounted_effects_block_reaching_store(effect):
    f = guarded()
    call = PrimitiveCallOccurrence("extra", "extra", f.source, f.occurrence,
        None if effect == "opaque" else "surface", "test.call", "test.call",
        effect_set=(effect,), resolution="opaque" if effect == "opaque" else "exact")
    assert relation(f, calls=(call,)).relation == "unknown"


@pytest.mark.parametrize("offset,height", [(32,64),(0,64),(64,65)])
def test_overlapping_or_wrapping_tiles_are_not_proved_disjoint(offset,height):
    f = guarded()
    change_expr(f,"half",literal=offset)
    f.accesses[-1] = replace(f.accesses[-1], region_shape=(height,))
    assert relation(f).relation != "disjoint"


def test_fresh_snapshot_does_not_reuse_stale_guard_proof():
    f = guarded()
    before = relation(f)
    assert before.relation == "disjoint"
    change_expr(f,"llimit",literal=9)
    assert relation(f).relation == "unknown"
    f.axes.clear()
    assert proof(f)._guard_coverage("store","load") is None
