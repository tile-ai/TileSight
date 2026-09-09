from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

from tests.test_cache_projection_contracts import _real_gemm_bundle
from tilesight_for_tilelang.backends.tilesight_h200.native import (
    _whole_kernel_scenario_sets,
)
from tilesight_for_tilelang.lowering.work import _resolve_dimension
from tilesight_for_tilelang.models import Diagnostic
from tilesight_for_tilelang.source_dag import assess_source_dag
from tilesight_for_tilelang.source_regions import (
    ExecutionScenario,
    _declared_uniform_buffer_value,
)
from tilesight_for_tilelang.source_semantics import SourceSemanticIndex


def test_restricted_dimension_resolves_uniform_buffer_subscript() -> None:
    assert _resolve_dimension("(lengths[0] + 63) // 64", {"lengths": 128}) == 2


def test_uniform_split_binding_requires_exact_division() -> None:
    assert _declared_uniform_buffer_value(
        "split_length_shared",
        {"seqlen_kv": 8192, "num_split": 16},
    ) == (
        512,
        (
            "python:seqlen_kv",
            "python:num_split",
            "proof:uniform_exact_split",
        ),
    )
    assert (
        _declared_uniform_buffer_value(
            "split_length_shared",
            {"seqlen_kv": 8193, "num_split": 16},
        )
        is None
    )


def test_unresolved_access_order_is_a_source_dag_blocker() -> None:
    bundle = _real_gemm_bundle()
    graph = bundle.resolved_schedule
    assert graph is not None
    diagnostic = Diagnostic(
        "VNEXT_ACCESS_ORDER_UNRESOLVED",
        "warning",
        "test witness",
        category="unsupported",
        stage="dependency",
        boundary="adapter.schedule",
    )
    unresolved = replace(
        bundle,
        resolved_schedule=replace(
            graph,
            diagnostics=(*graph.diagnostics, diagnostic),
        ),
    )
    assessment = assess_source_dag(unresolved)
    assert assessment.status == "partial"
    assert "unresolved_dependency_order" in assessment.blocking_reasons


def test_whole_kernel_scenarios_keep_common_work_and_respect_nesting() -> None:
    def scenario(control: str, outcome: str, phases: tuple[str, ...]):
        return ExecutionScenario(
            scenario_id=f"source.scenario.{control}.{outcome}",
            predicate_control_ids=(control,),
            active_region_ids=(),
            active_phase_ids=phases,
            binding_evidence_ids=(f"expr.{control}",),
            mutual_exclusion_proof_ids=(control,),
            exhaustive_proof_ids=(control,),
        )

    plan = SimpleNamespace(
        topology=(
            SimpleNamespace(
                source_fact_id="outer",
                source_kind="control",
                disposition="scenario_predicate",
                condition_expr_id="expr.outer",
                condition_dependency_kinds=("parameter",),
                launch_invariance_proof_ids=("expr.outer",),
            ),
            SimpleNamespace(
                source_fact_id="inner",
                source_kind="control",
                disposition="scenario_predicate",
                condition_expr_id="expr.inner",
                condition_dependency_kinds=("parameter",),
                launch_invariance_proof_ids=("expr.inner",),
            ),
        ),
        scenarios=(
            scenario("outer", "true", ("outer_true", "inner_true", "inner_false")),
            scenario("outer", "false", ("outer_false",)),
            scenario("inner", "true", ("inner_true",)),
            scenario("inner", "false", ("inner_false",)),
        ),
    )
    expanded = _whole_kernel_scenario_sets(
        plan,
        ("common", "outer_true", "outer_false", "inner_true", "inner_false"),
    )
    assert len(expanded) == 4
    active_sets = [set(item[2]) for item in expanded]
    assert all("common" in active for active in active_sets)
    assert {frozenset(active) for active in active_sets} == {
        frozenset(("common", "outer_true", "inner_true")),
        frozenset(("common", "outer_true", "inner_false")),
        frozenset(("common", "outer_false")),
    }


def test_shared_load_predicate_is_runtime_state_not_launch_invariant() -> None:
    def expression(
        expression_id: str,
        opcode: str,
        expression_class: str,
        *,
        operands: tuple[str, ...] = (),
        access_leaf_id: str | None = None,
    ) -> SimpleNamespace:
        return SimpleNamespace(
            id=expression_id,
            opcode=opcode,
            expression_class=expression_class,
            operand_ids=operands,
            access_leaf_id=access_leaf_id,
        )

    semantic = SimpleNamespace(
        root_region_id="region.root",
        regions=(
            SimpleNamespace(
                id="region.root",
                parent_id=None,
                child_ids=(),
            ),
        ),
        loops=(),
        axes=(SimpleNamespace(id="axis.i", name="i"),),
        controls=(),
        calls=(),
        accesses=(
            SimpleNamespace(id="access.left", index_root_ids=("expr.i",)),
            SimpleNamespace(id="access.right", index_root_ids=("expr.i.plus.1",)),
        ),
        expressions=(
            expression("expr.i", "var:i", "reference"),
            expression("expr.one", "literal", "literal"),
            expression(
                "expr.i.plus.1",
                "add",
                "compute",
                operands=("expr.i", "expr.one"),
            ),
            expression(
                "expr.shared.i",
                "buffer.load",
                "load",
                access_leaf_id="access.left",
            ),
            expression(
                "expr.shared.i.plus.1",
                "buffer.load",
                "load",
                access_leaf_id="access.right",
            ),
            expression(
                "expr.predicate",
                "gt",
                "compute",
                operands=("expr.shared.i", "expr.shared.i.plus.1"),
            ),
        ),
    )
    dependencies = SourceSemanticIndex(semantic).expression_dependencies(
        "expr.predicate"
    )
    assert dependencies.depends_on_runtime_state
    assert dependencies.access_ids == ("access.left", "access.right")
    assert dependencies.variable_names == ("i",)
