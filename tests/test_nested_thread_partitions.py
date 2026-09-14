"""Nested lane predicates refine a proved actor, never an operator family."""
from dataclasses import replace
from types import SimpleNamespace

from tests.test_workload_values import fixture
from tilesight_for_tilelang.model.graph.partition import (
    infer_warp_specialized_partitions, partition_thread_coordinates,
)
from tilesight_for_tilelang.vnext_schema import ControlFact, SemanticAxisFact


def nested_fixture(*, prefix=False, unknown=False, lane_name="irrelevant"):
    f = fixture()
    f.buffers[0] = replace(f.buffers[0], scope="dynamic_shared")
    f.axes.append(SemanticAxisFact(
        "lane_axis", "lane_axis", replace(f.source, details={"axis_min": 0}),
        f.occurrence, "original_axis_label", 384, "thread_binding", binding_tag="threadIdx.x",
    ))
    f.region("threads", kind="loop")
    f.regions[-1] = replace(f.regions[-1], loop_axis_id="lane_axis")
    f.expr("lane", "var:" + lane_name, details={"bound_axis_fact_id": "lane_axis"})
    f.expr("zero", "literal", literal=0)
    f.expr("cut1", "literal", literal=128)
    f.expr("cut2", "literal", literal=256)
    f.expr("outer_cond", "lt", ("lane", "cut1"))
    f.expr("inner_cond", "lt", ("lane", "cut2"))
    if unknown:
        f.expr("data", "var:missing_value")
        f.expr("maybe", "and", ("inner_cond", "data"))
    f.region("outer", "threads", "branch")
    f.region("producer", "outer", "sequence")
    f.region("rest", "outer", "sequence")
    f.memory("write", f.region("producer_op", "producer"), "write", "zero", "zero")
    if prefix:
        f.memory("prefix", f.region("common_op", "rest"), "read", "zero")
    f.region("inner", "rest", "branch")
    f.region("consumer0", "inner", "sequence")
    f.region("consumer1", "inner", "sequence")
    f.memory("read0", f.region("consumer0_op", "consumer0"), "read", "zero")
    f.memory("read1", f.region("consumer1_op", "consumer1"), "read", "zero")
    controls = (
        ControlFact("outer_control", "outer_control", f.source, f.occurrence,
                    "conditional_branch", "outer", condition_expr_id="outer_cond",
                    true_region_id="producer", false_region_id="rest"),
        ControlFact("inner_control", "inner_control", f.source, f.occurrence,
                    "conditional_branch", "inner", condition_expr_id="maybe" if unknown else "inner_cond",
                    true_region_id="consumer0", false_region_id="consumer1"),
    )
    return replace(f.semantic(), controls=controls)


def test_nested_leaf_domains_include_ancestor_false_guard():
    semantic = nested_fixture()
    parts = infer_warp_specialized_partitions(semantic)
    assert [p.region_id for p in parts] == ["producer", "consumer0", "consumer1"]
    assert [p.role for p in parts] == ["producer", "consumer", "consumer"]
    domains = [partition_thread_coordinates(semantic, p)[1] for p in parts]
    assert domains == [tuple((v,) for v in range(a, b)) for a, b in ((0, 128), (128, 256), (256, 384))]
    assert set.union(*(set(d) for d in domains)) == {(v,) for v in range(384)}
    assert "outer_control" in parts[1].evidence_ids
    assert "inner_control" in parts[1].evidence_ids


def test_nested_actor_assignment_is_unique_in_formal_projector():
    from tilesight_for_tilelang.model.graph.actor_projector import project_phase_actor_bindings

    semantic = nested_fixture()
    bundle = SimpleNamespace(semantic=semantic, candidate_actions=(), compiled_constraints=None,
                             physical_overlay=None)
    phases = tuple(SimpleNamespace(id=str(i), semantic_region_ids=(region,), candidate_action_ids=())
                   for i, region in enumerate(("producer_op", "consumer0_op", "consumer1_op")))
    result = project_phase_actor_bindings(bundle, phases, ())
    assert [p.role for p in result] == ["producer", "consumer", "consumer"]
    assert len({p.source_actor_id for p in result}) == 3
    assert all(p.source_actor_id and not p.ambiguous for p in result)


def test_no_name_based_thread_or_kernel_classification():
    original = nested_fixture()
    renamed = replace(nested_fixture(lane_name="completely_renamed"), kernel_id="not_bmm")
    assert infer_warp_specialized_partitions(original) == infer_warp_specialized_partitions(renamed)


def test_shared_prefix_is_not_duplicated_into_two_consumers():
    semantic = nested_fixture(prefix=True)
    parts = infer_warp_specialized_partitions(semantic)
    assert [p.region_id for p in parts] == ["producer", "rest"]
    assert len(partition_thread_coordinates(semantic, parts[1])[1]) == 256


def test_data_predicate_does_not_split_actor():
    parts = infer_warp_specialized_partitions(nested_fixture(unknown=True))
    assert [p.region_id for p in parts] == ["producer", "rest"]


def test_reversed_inner_predicate_complements_only_parent_domain():
    semantic = nested_fixture()
    semantic = replace(semantic, expressions=tuple(
        replace(e, opcode="ge") if e.id == "inner_cond" else e for e in semantic.expressions))
    parts = infer_warp_specialized_partitions(semantic)
    assert partition_thread_coordinates(semantic, parts[1])[1] == tuple((i,) for i in range(256, 384))
    assert partition_thread_coordinates(semantic, parts[2])[1] == tuple((i,) for i in range(128, 256))
