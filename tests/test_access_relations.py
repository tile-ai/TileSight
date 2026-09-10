"""One access contract for actor, dependency, validation and Work consumers."""

from dataclasses import replace
from types import SimpleNamespace

import pytest

from tests.test_workload_values import fixture
from tilesight_for_tilelang.access_relations import AccessRelationIndex, AccessUseIndex
from tilesight_for_tilelang.vnext_schema import (
    CandidateScheduleAction,
    SemanticAxisFact,
    SemanticLoopFact,
)


def rectangles(offsets=(0, 64, 0), widths=(64, 64, 64), axis_tag=None):
    f = fixture()
    if axis_tag:
        f.axes.append(
            SemanticAxisFact(
                "axis",
                "axis",
                replace(f.source, details={"axis_min": 0}),
                f.occurrence,
                "display",
                384,
                "thread_binding" if axis_tag != "serial" else "spatial",
                binding_tag=None if axis_tag == "serial" else axis_tag,
            )
        )
        f.expr("base", "var:display", details={"bound_axis_fact_id": "axis"})
    for i, offset in enumerate(offsets):
        f.expr(f"c{i}", "literal", literal=offset)
        root = f.expr(f"index{i}", "add", ("base", f"c{i}")) if axis_tag else f"c{i}"
        f.memory(f"a{i}", f.region(f"r{i}"), "read" if i == 2 else "write", root)
        f.accesses[-1] = replace(f.accesses[-1], region_shape=(widths[i],))
    return f


def test_rectangles_and_same_cta_invariant_base():
    for tag in (None, "blockIdx.x"):
        index = AccessRelationIndex(rectangles(axis_tag=tag).semantic())
        assert index.compare("a0", "a1").relation == "disjoint"
        assert index.compare("a0", "a2").left_covers_right


@pytest.mark.parametrize("tag", ["threadIdx.x", "serial"])
def test_same_axis_identity_does_not_align_dynamic_instances(tag):
    index = AccessRelationIndex(rectangles(axis_tag=tag).semantic())
    assert index.compare("a0", "a1").relation == "unknown"
    assert not index.compare("a0", "a1").left_covers_right


def project(f):
    from tilesight_for_tilelang.dependency_projector import project_dependencies

    semantic = f.semantic()
    actions = tuple(
        CandidateScheduleAction(
            f"action{i}",
            (op.region_id,),
            operation_ids=(op.id,),
            access_ids=op.access_ids,
            producer_id="test",
            producer_version="1",
        )
        for i, op in enumerate(semantic.operations)
    )
    phases = tuple(
        SimpleNamespace(
            id=f"phase{i}",
            candidate_action_ids=(a.id,),
            semantic_region_ids=a.semantic_region_ids,
            actor_id="actor:generic",
        )
        for i, a in enumerate(actions)
    )
    bundle = SimpleNamespace(
        semantic=semantic,
        candidate_actions=actions,
        derived_evidence=(),
        physical_overlay=None,
    )
    return project_dependencies(bundle, phases)


@pytest.mark.parametrize("offset,width", [(64, 64), (0, 32)])
def test_disjoint_or_partial_write_does_not_kill_earlier_writer(offset, width):
    result = project(rectangles((0, offset, 0), (64, width, 64)))
    assert ("phase0", "phase2", "read_after_write") in {
        (d.source_phase_id, d.target_phase_id, d.kind) for d in result.dependencies
    }
    if offset == 64:
        assert not any(
            d.source_phase_id == "phase1" and d.target_phase_id == "phase2"
            for d in result.dependencies
        )


def test_full_overwrite_can_remove_earlier_writer():
    result = project(rectangles((0, 0, 0)))
    assert not any(
        d.source_phase_id == "phase0" and d.target_phase_id == "phase2"
        for d in result.dependencies
    )
    assert any(
        d.source_phase_id == "phase1" and d.target_phase_id == "phase2"
        for d in result.dependencies
    )


def test_region_query_does_not_execute_mutable_state_solver(monkeypatch):
    from tilesight_for_tilelang.workload_values import WorkloadValueResolver

    def forbidden(*args, **kwargs):
        raise AssertionError("region comparison must not interpret memory state")

    monkeypatch.setattr(WorkloadValueResolver, "evaluate", forbidden)
    f = rectangles(axis_tag="blockIdx.x")
    assert AccessRelationIndex(f.semantic()).compare("a0", "a1").relation == "disjoint"
    # An unresolved input load used as an index must remain unknown, without
    # recursively evaluating the numeric data that the kernel processes.
    load = f.expr("state", "buffer.load", access="a2")
    f.accesses[0] = replace(f.accesses[0], index_root_ids=(load,))
    assert AccessRelationIndex(f.semantic()).compare("a0", "a1").relation == "unknown"


def header_fixture(count=0):
    f = fixture()
    f.expr("zero", "literal", literal=0)
    f.region("outer", kind="loop")
    f.region("inner", "outer", kind="loop")
    f.memory("load", "inner", "read", "zero")
    f.operations.clear()  # direct header load, not a body operation
    for aid, size in [("outer_axis", 3), ("inner_axis", count)]:
        f.axes.append(
            SemanticAxisFact(
                aid,
                aid,
                replace(f.source, details={"axis_min": 0}),
                f.occurrence,
                aid,
                size,
                "reduction",
            )
        )
    f.accesses[0] = replace(
        f.accesses[0],
        occurrence_ids=("for:inner",),
        enclosing_axis_ids=("outer_axis", "inner_axis"),
    )
    loop = SemanticLoopFact(
        "loop",
        "loop",
        f.source,
        ("for:inner",),
        "inner",
        "inner_axis",
        "finite",
        None,
        trip_count_expr_id="value:load",
    )
    return replace(f.semantic(), loops=(loop,))


def test_header_use_survives_count_binding():
    semantic = header_fixture()
    before = AccessUseIndex(semantic).uses("load")
    bound = replace(
        semantic,
        loops=(replace(semantic.loops[0], trip_count=0, trip_count_expr_id=None),),
    )
    assert before == AccessUseIndex(bound).uses("load")
    assert [(u.owner_fact_id, u.region_id, u.role) for u in before] == [
        ("loop", "inner", "loop_bound")
    ]


@pytest.mark.parametrize("count", [0, 7])
def test_header_work_does_not_multiply_inner_extent_or_erase_input_load(count):
    from tilesight_for_tilelang.lowering.contracts import WorkDomainOwnership
    from tilesight_for_tilelang.source_work import project_source_access_footprint

    semantic = header_fixture(count)
    source = SimpleNamespace(bundle=SimpleNamespace(semantic=semantic))
    projection = project_source_access_footprint(
        source,
        access_ids=("load",),
        domain_ownership=WorkDomainOwnership(()),
        scalar_buffer_values={"buf": 7},
    )
    assert projection.read_bytes == 12  # 3 outer entries, one int32 load each


def test_definition_reference_does_not_reassign_earlier_load():
    from tilesight_for_tilelang.vnext_schema import VariableDefinitionFact

    semantic = header_fixture()
    load = semantic.accesses[0]
    expr = semantic.expressions[-1]
    definition = VariableDefinitionFact(
        "def",
        "def",
        expr.source,
        expr.occurrence_ids,
        "temp",
        "bind",
        "value:load",
        "op:definition",
        "outer",
        None,
    )
    # A direct operation retains ownership even if a later loop references it.
    # Build the operation using the canonical base fixture template.
    from tests.test_vnext_phase0_contracts import _valid_bundle

    op = replace(
        _valid_bundle().semantic.operations[0],
        id="op:definition",
        region_id="outer",
        access_ids=(load.id,),
    )
    ref = replace(
        expr,
        id="ref",
        stable_id="ref",
        opcode="var:temp",
        expression_class="reference",
        access_leaf_id=None,
        operand_ids=("value:load",),
        definition_id="def",
    )
    semantic = replace(
        semantic,
        operations=(op,),
        expressions=(*semantic.expressions, ref),
        variable_definitions=(definition,),
        loops=(replace(semantic.loops[0], trip_count_expr_id="ref"),),
    )
    uses = AccessUseIndex(semantic).uses(load.id)
    assert len(uses) == 1 and uses[0].region_id == "outer"
