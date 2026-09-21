"""Source access ownership and bounded dependence proofs, including counterexamples."""

from dataclasses import replace
from types import SimpleNamespace

import pytest

from tests.test_workload_values import fixture
from tilesight_for_tilelang.model.backends.tilesight.memory_costs import (
    _supplemental_access_accounting,
)
from tilesight_for_tilelang.model.graph.access_relations import (
    AccessRelationIndex,
    AccessUseIndex,
)
from tilesight_for_tilelang.vnext_schema import ControlFact, SemanticAxisFact


def indirect():
    f = fixture()
    f.expr("zero", "literal", literal=0)
    load = f.memory("address", f.region("address"), "read", "zero")
    f.operations.clear()  # directly evaluated in the consumer, not a prior Bind
    f.memory("data", f.region("consumer"), "read", load)
    return f


def test_address_and_predicate_roles_have_one_owner_and_preserve_operands():
    f = indirect()
    f.accesses[-1] = replace(f.accesses[-1], predicate_expr_id="value:address")
    semantic = f.semantic()
    uses = AccessUseIndex(semantic)
    assert uses.owner_ids("address") == ("op:data",)
    assert len(uses.uses("address")) == 2
    assert uses.regions("address") == ("consumer",)
    assert semantic.operations[0].access_ids == ("data",)


def test_nested_address_loads_follow_access_indices():
    f = indirect()
    f.expr("outer", "buffer.load", access="data")
    f.operations.clear()
    f.memory("final", f.region("final"), "read", "outer")
    uses = AccessUseIndex(f.semantic())
    assert uses.owner_ids("address") == uses.owner_ids("data") == ("op:final",)


def test_candidate_action_owns_address_without_creating_an_orphan():
    from tilesight_for_tilelang.model.semantics.extract import _SemanticExtractor

    f = indirect()
    actions = _SemanticExtractor._actions(
        SimpleNamespace(_new_id=lambda prefix: prefix + "1"), f.semantic(), ()
    )
    assert len(actions) == 1
    assert actions[0].semantic_region_ids == ("consumer",)
    assert actions[0].access_ids == ("data", "address")


@pytest.mark.parametrize(
    "disposition,expected_calls",
    [
        ("work", 1),
        ("structural_zero", 1),
        ("predicate_disabled", 0),
        ("unused_local_work", 0),
    ],
)
def test_supplemental_service_uses_same_execution_disposition(
    monkeypatch, disposition, expected_calls
):
    from tilesight_for_tilelang.model.backends.tilesight import memory_costs as module

    f = indirect()
    dag = SimpleNamespace(bundle=SimpleNamespace(semantic=f.semantic()))
    work = SimpleNamespace(
        accounting_dispositions=(
            SimpleNamespace(
                semantic_operation_id="op:data",
                phase_id="phase",
                disposition=disposition,
            ),
        ),
        domain_ownership=None,
        interpreted_operations=(),
    )
    monkeypatch.setattr(
        module.PhaseFactIndex,
        "build",
        lambda bundle: SimpleNamespace(
            direct_phase_ids_for_semantic_fact=lambda aid: ("phase",)
        ),
    )
    calls = []

    def footprint(*args, **kwargs):
        calls.append(kwargs["access_ids"])
        return SimpleNamespace(access_footprints=(("read", "global", "int32", 4),))

    monkeypatch.setattr(module, "project_source_access_footprint", footprint)
    projections = module._standalone_access_projections(
        dag,
        work,
        parameter_bindings=None,
        buffer_shape_overrides=None,
        scalar_buffer_values=None,
    )
    assert len(calls) == expected_calls
    assert calls == ([("address",)] if expected_calls else [])
    evidence = module._standalone_global_cache_accesses(dag, projections)
    assert sum(x.ddr_bytes_per_phase_occurrence for x in evidence) == 4 * expected_calls
    if disposition == "work":
        evidence = (
            *evidence,
            SimpleNamespace(
                semantic_access_ids=("data",), phase_id="phase", transport="main"
            ),
        )
    dispositions = {
        x.semantic_access_id: x
        for x in module._access_dispositions(dag, work, evidence, projections)
    }
    assert dispositions["address"].disposition == (
        "cache_modeled" if expected_calls else disposition
    )


@pytest.mark.parametrize(
    "disposition,expected",
    [
        ("work", "work"),
        ("structural_zero", "work"),
        ("predicate_disabled", "predicate_disabled"),
        ("unused_local_work", "unused_local_work"),
    ],
)
def test_supplemental_disposition_does_not_inherit_main_zero(disposition, expected):
    f = indirect()
    work = SimpleNamespace(
        accounting_dispositions=(
            SimpleNamespace(
                semantic_operation_id="op:data",
                phase_id="phase",
                disposition=disposition,
            ),
        )
    )
    assert _supplemental_access_accounting(f.semantic(), work)["address"] == (
        ("op:data",),
        "phase",
        expected,
    )


def branches(scope="local", extent=384, tag="threadIdx.x", minimum=0):
    f = fixture()
    f.buffers[0] = replace(
        f.buffers[0],
        scope=scope,
        source=replace(
            f.source,
            details={
                "allocation_origin": "local_allocation",
                "storage_identity": "private",
            },
        ),
    )
    f.axes.append(
        SemanticAxisFact(
            "axis",
            "axis",
            replace(f.source, details={"axis_min": minimum}),
            f.occurrence,
            "not_a_semantic_identity",
            extent,
            "thread_binding" if tag else "serial",
            binding_tag=tag,
        )
    )
    f.expr("axis-value", "var:unimportant", details={"bound_axis_fact_id": "axis"})
    f.expr("zero", "literal", literal=0)
    f.expr("guard", "lt", ("axis-value", "zero"))
    f.region("branch", kind="branch")
    for arm in ("yes", "no"):
        f.region(arm, "branch", "branch")
        f.memory(arm, f.region("op-" + arm, arm), "write", "zero", "zero")
    return replace(
        f.semantic(),
        controls=(
            ControlFact(
                "if",
                "if",
                f.source,
                f.occurrence,
                "conditional_branch",
                "branch",
                condition_expr_id="guard",
                true_region_id="yes",
                false_region_id="no",
            ),
        ),
    )


@pytest.mark.parametrize(
    "scope,expected",
    [
        ("local", "disjoint"),
        ("fragment", "may_overlap"),
        # R3: proved local.var allocations now support branch exclusion only.
        ("scalar_state", "disjoint"),
        ("shared", "may_overlap"),
        ("global", "may_overlap"),
    ],
)
def test_proved_private_allocations_have_thread_partition_exclusion(scope, expected):
    relation = AccessRelationIndex(branches(scope)).compare("yes", "no")
    assert relation.relation == expected
    if scope in {"local", "scalar_state"}:
        assert relation.reason == "private_invariant_opposite_branches"
        assert not relation.left_covers_right


@pytest.mark.parametrize(
    "extent,minimum,expected",
    [(1, 0, "disjoint"), (2, 0, "may_overlap"), (1, "k", "may_overlap")],
)
def test_unit_loop_requires_invariant_minimum(extent, minimum, expected):
    assert (
        AccessRelationIndex(branches(extent=extent, tag=None, minimum=minimum))
        .compare("yes", "no")
        .relation
        == expected
    )


def residue_fixture(store=False):
    f = fixture()
    f.expr("zero", "literal", literal=0)
    f.expr("scale", "literal", literal=128)
    f.expr("half", "literal", literal=64)
    f.expr("unknown", "var:arbitrary")
    f.expr("aligned", "mul", ("unknown", "scale"))
    base = "aligned"
    if store:
        f.buffers.append(
            replace(
                f.buffers[0],
                id="private",
                stable_id="private",
                scope="local",
                source=replace(
                    f.source,
                    details={
                        "allocation_origin": "local_allocation",
                        "storage_identity": "private-storage",
                    },
                ),
            )
        )
        f.memory("store", f.region("store"), "write", "zero", "aligned")
        f.accesses[-1] = replace(f.accesses[-1], buffer_id="private")
        base = f.memory("load", f.region("load"), "read", "zero")
        f.accesses[-1] = replace(f.accesses[-1], buffer_id="private")
    f.expr("offset", "add", (base, "half"))
    for name, root in (("left", base), ("right", "offset")):
        f.memory(name, f.region(name), "write", root, "zero")
        f.accesses[-1] = replace(f.accesses[-1], region_shape=(64,))
    return f


@pytest.mark.parametrize("store", [False, True])
def test_integer_residue_does_not_require_equal_dynamic_coordinates(store, monkeypatch):
    from tilesight_for_tilelang.workload_values import WorkloadValueResolver

    monkeypatch.setattr(
        WorkloadValueResolver,
        "evaluate",
        lambda *args, **kwargs: pytest.fail("numeric resolver used"),
    )
    relation = AccessRelationIndex(residue_fixture(store).semantic()).compare(
        "left", "right"
    )
    assert relation.relation == "disjoint"
    assert relation.reason == "integer_residue_rectangles"
    assert not relation.left_covers_right


def test_storage_alias_prevents_mutable_scalar_proof():
    f = residue_fixture(True)
    f.buffers.append(replace(f.buffers[-1], id="alias", stable_id="alias"))
    assert (
        AccessRelationIndex(f.semantic()).compare("left", "right").relation == "unknown"
    )


def test_direct_region_minimum_address_wrapper_preserves_integer_residue():
    f = residue_fixture(True)
    f.expr("address-wrapper", "address.from_value", ("value:load",))
    f.expressions[-1] = replace(
        f.expressions[-1], expression_class="reference", root_kind="address"
    )
    f.accesses[-2] = replace(f.accesses[-2], index_root_ids=("address-wrapper",))
    relation = AccessRelationIndex(f.semantic()).compare("left", "right")
    assert relation.relation == "disjoint" and "store" in relation.evidence_ids


@pytest.mark.parametrize(
    "effect,expected",
    [
        ("memory_write", "unknown"),
        ("atomic", "unknown"),
        ("pure_arithmetic", "disjoint"),
        ("control", "disjoint"),
        ("sync", "disjoint"),
    ],
)
def test_exact_call_without_write_set_is_not_transparent(effect, expected):
    from tilesight_for_tilelang.vnext_schema import PrimitiveCallOccurrence

    f = residue_fixture(True)
    call = PrimitiveCallOccurrence(
        "call",
        "call",
        f.source,
        f.occurrence,
        "surface",
        "source.call",
        "source.call",
        effect_set=(effect,),
        resolution="exact",
    )
    semantic = replace(f.semantic(), calls=(call,))
    assert AccessRelationIndex(semantic).compare("left", "right").relation == expected


def test_intervening_possible_write_prevents_reaching_store_proof():
    f = residue_fixture(True)
    f.accesses[0] = replace(f.accesses[0], predicate_expr_id="unknown")
    assert (
        AccessRelationIndex(f.semantic()).compare("left", "right").relation == "unknown"
    )


def test_wrapping_residue_interval_remains_unknown():
    f = residue_fixture()
    f.accesses[-1] = replace(f.accesses[-1], region_shape=(65,))
    assert (
        AccessRelationIndex(f.semantic()).compare("left", "right").relation == "unknown"
    )
