from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import pytest

from tests.test_cache_projection_contracts import _real_gemm_bundle
from tilesight_for_tilelang.backends.tilesight_h200.native import (
    SourceStructureUnsupported,
    _partition_static_phases,
    _whole_kernel_scenario_sets,
)
from tilesight_for_tilelang.branch_partition import (
    infer_warp_specialized_partitions,
    prove_parameterized_selectors,
)
from tilesight_for_tilelang.lowering.work import _resolve_dimension
from tilesight_for_tilelang.models import Diagnostic
from tilesight_for_tilelang.source_dag import assess_source_dag
from tilesight_for_tilelang.source_regions import (
    ExecutionScenario,
)
from tilesight_for_tilelang.source_semantics import SourceSemanticIndex


def test_warp_specialization_is_proved_from_structure_not_kernel_class() -> None:
    semantic = _real_gemm_bundle().semantic

    partitions = infer_warp_specialized_partitions(semantic)
    renamed = infer_warp_specialized_partitions(
        replace(semantic, kernel_id="arbitrary-user-kernel-without-a-family")
    )

    assert partitions == renamed
    assert [(item.side, item.role) for item in partitions] == [
        ("true", "producer"),
        ("false", "consumer"),
    ]
    assert all(
        evidence_id.startswith(("control:", "expr:", "region:", "buffer:"))
        for item in partitions
        for evidence_id in item.evidence_ids
    )


def test_thread_predicate_without_cross_partition_dataflow_is_not_warp_specialization() -> (
    None
):
    semantic = _real_gemm_bundle().semantic
    without_exchange_storage = replace(
        semantic,
        buffers=tuple(
            replace(buffer, scope="global")
            if buffer.scope in {"shared", "dynamic_shared", "tensor_memory"}
            else buffer
            for buffer in semantic.buffers
        ),
    )

    assert infer_warp_specialized_partitions(without_exchange_storage) == ()


def test_parameterized_selector_is_not_a_kernel_classification() -> None:
    semantic = _real_gemm_bundle().semantic
    proofs = prove_parameterized_selectors(semantic)

    assert len(proofs) == 2
    assert all(proof.periodic_iterations == 16 for proof in proofs)
    assert all(proof.stages == 3 for proof in proofs)
    assert all(
        [item.selected_iteration_count for item in proof.candidate_counts] == [6, 5, 5]
        for proof in proofs
    )
    assert proofs == prove_parameterized_selectors(
        replace(semantic, kernel_id="arbitrary-user-kernel-without-a-family")
    )


def test_selector_changed_comparison_is_not_folded() -> None:
    semantic = _real_gemm_bundle().semantic
    proofs = prove_parameterized_selectors(semantic)
    selector_ids = {item.selector_expr_id for item in proofs}
    changed = replace(
        semantic,
        expressions=tuple(
            replace(item, opcode="ne") if item.id in selector_ids else item
            for item in semantic.expressions
        ),
    )
    assert prove_parameterized_selectors(changed) == ()


def test_integer_range_proof_preserves_partial_tail_and_nonzero_origin() -> None:
    def make_index(start, extent):
        region = SimpleNamespace(id="root", parent_id=None, child_ids=())

        def expr(id, opcode, operands=(), literal=None):
            return SimpleNamespace(
                id=id,
                opcode=opcode,
                operand_ids=operands,
                literal=literal,
                expression_class="reference",
                access_leaf_id=None,
            )

        semantic = SimpleNamespace(
            root_region_id="root",
            regions=(region,),
            loops=(SimpleNamespace(id="loop", axis_id="axis", region_id="root"),),
            axes=(
                SimpleNamespace(
                    id="axis",
                    name="tile",
                    extent=extent,
                    source=SimpleNamespace(details={"axis_min": start}),
                ),
            ),
            controls=(),
            calls=(),
            accesses=(),
            expressions=(
                expr("tile", "var:tile"),
                expr("one", "intimm", literal=1),
                expr("width", "intimm", literal=64),
                expr("limit", "intimm", literal=8192),
                expr("next", "add", ("tile", "one")),
                expr("end", "mul", ("next", "width")),
                expr("fits", "le", ("end", "limit")),
            ),
        )
        return SourceSemanticIndex(semantic)

    assert make_index(0, 128).condition_truth("fits", {}, "root") is True
    assert make_index(0, 129).condition_truth("fits", {}, "root") is None
    assert make_index(128, 1).condition_truth("fits", {}, "root") is False
    assert make_index(0, 128).condition_truth("fits", {"tile": 127}, "root") is True


def test_frozen_parallel_and_selector_axes_are_not_finite_loops() -> None:
    from tilesight_for_tilelang.source_dag import SourceDAG, assess_periodic_readiness
    from tilesight_for_tilelang.source_regions import build_execution_region_plan
    from tilesight_for_tilelang.source_work import project_source_work

    bundle = _real_gemm_bundle()
    source = SourceDAG(
        bundle, assess_source_dag(bundle), assess_periodic_readiness(bundle), None, None
    )
    plan = build_execution_region_plan(source)
    work = project_source_work(
        source, finite_region_axis_ids=plan.finite_region_axis_ids
    )
    assert plan.finite_region_axis_ids == ()
    assert len(source.graph.periodic_annotations) == 1
    assert source.graph.periodic_annotations[0].iterations == 16
    owners = {
        item.axis_fact_id: item.applied_multiplier_owner
        for item in work.multiplicity.entries
    }
    assert all(
        owners[item.id] == "work"
        for item in bundle.semantic.axes
        if item.kind == "parallel"
    )
    assert all(
        owners[item.candidate_axis_id] == "predicate"
        for item in plan.branch_partition_proofs
    )
    contractions = [
        item.compute.value
        for item in work.interpreted_operations
        if item.compute.value and item.compute.value.kind == "contraction"
    ]
    assert sum(item.flops for item in contractions) == 2 * 128 * 128 * 64


def test_thread_partition_initialization_is_kept_before_merged_periodic_body() -> None:
    from tilesight_for_tilelang.backends.tilesight_h200.periodic import (
        _phase_ids_by_annotation,
    )
    from tilesight_for_tilelang.source_dag import SourceDAG, assess_periodic_readiness

    bundle = _real_gemm_bundle()
    source = SourceDAG(
        bundle, assess_source_dag(bundle), assess_periodic_readiness(bundle), None, None
    )
    annotation = source.graph.periodic_annotations[0]
    ids = _phase_ids_by_annotation(source)[annotation.id]
    before, body, after = _partition_static_phases(
        source, ids, semantic_loop_ids=annotation.semantic_loop_ids
    )
    assert set(body) == set(ids)
    assert (
        len(before + body + after)
        == len(set(before + body + after))
        == len(source.graph.phases)
    )
    assert set(before + body + after) == {p.id for p in source.graph.phases}
    positions = {p.id: i for i, p in enumerate(source.graph.phases)}
    assert any(positions[p] > min(positions[b] for b in body) for p in before)
    phases = {p.id: p for p in source.graph.phases}
    actions = {a.id: a for a in bundle.candidate_actions}
    operations = {o.id: o for o in bundle.semantic.operations}
    assert any(
        operations[op].kind == "fill"
        for p in before
        for a in phases[p].candidate_action_ids
        for op in actions[a].operation_ids
    )
    # No shared exchange means the thread partition proof no longer holds.
    changed = replace(
        bundle,
        semantic=replace(
            bundle.semantic,
            buffers=tuple(
                replace(b, scope="global")
                if b.scope in {"shared", "dynamic_shared", "tensor_memory"}
                else b
                for b in bundle.semantic.buffers
            ),
        ),
    )
    with pytest.raises(SourceStructureUnsupported, match="unique thread partition"):
        _partition_static_phases(
            replace(source, bundle=changed),
            ids,
            semantic_loop_ids=annotation.semantic_loop_ids,
        )


def test_enabled_phases_share_predicate_proof_and_preserve_unknown_branches() -> None:
    semantic = SimpleNamespace(
        root_region_id="root",
        regions=(
            SimpleNamespace(id="root", parent_id=None, child_ids=("yes", "no")),
            SimpleNamespace(id="yes", parent_id="root", child_ids=()),
            SimpleNamespace(id="no", parent_id="root", child_ids=()),
        ),
        axes=(),
        loops=(),
        accesses=(),
        calls=(),
        controls=(
            SimpleNamespace(
                id="if",
                kind="conditional_branch",
                condition_expr_id="flag",
                true_region_id="yes",
                false_region_id="no",
            ),
        ),
        expressions=(
            SimpleNamespace(
                id="flag",
                opcode="var:flag",
                operand_ids=(),
                literal=None,
                expression_class="reference",
                access_leaf_id=None,
            ),
        ),
    )
    index = SourceSemanticIndex(semantic)
    phases = tuple(
        SimpleNamespace(id=name, semantic_region_ids=origins)
        for name, origins in (
            ("common", ("root",)),
            ("true_work", ("yes",)),
            ("false_work", ("no",)),
            ("mixed", ("yes", "no")),
        )
    )
    assert index.enabled_phase_ids(phases, {}) == {p.id for p in phases}
    assert index.enabled_phase_ids(phases, {"flag": 1}) == {
        "common",
        "true_work",
        "mixed",
    }
    assert index.enabled_phase_ids(phases, {"flag": 0}) == {
        "common",
        "false_work",
        "mixed",
    }


def test_multi_consumer_buffer_preserves_independent_release_constraints() -> None:
    from tilesight_for_tilelang.backends.tilesight_h200.periodic import _token_buffers

    source = SimpleNamespace(
        graph=SimpleNamespace(
            pipeline_buffers=(
                SimpleNamespace(
                    id="buffer",
                    producer_phase_ids=("load",),
                    consumer_phase_ids=("use_a", "use_b"),
                    capacity=3,
                    evidence_ids=("shared-storage",),
                ),
            )
        )
    )
    tokens, errors = _token_buffers(source, {"load", "use_a", "use_b"}, 3)
    assert errors == ()
    assert {
        (token.producer_phase_id, token.consumer_phase_id, token.capacity)
        for token in tokens
    } == {
        ("load", "use_a", 3),
        ("load", "use_b", 3),
    }
    assert all(
        token.acquire_offset_s == 0 and token.release_offset_s is None
        for token in tokens
    )


def test_restricted_dimension_resolves_uniform_buffer_subscript() -> None:
    assert _resolve_dimension("(lengths[0] + 63) // 64", {"lengths": 128}) == 2


def test_binding_does_not_invent_buffer_contents_or_loop_variables() -> None:
    from types import SimpleNamespace
    from dataclasses import replace
    from tilesight_for_tilelang.source_regions import build_source_binding_context

    bundle = _real_gemm_bundle()
    buffers = tuple(replace(b, name='split_length_shared') for b in bundle.semantic.buffers)
    bundle = replace(bundle, semantic=replace(bundle.semantic, buffers=buffers))
    context = build_source_binding_context(SimpleNamespace(bundle=bundle), scalar_parameters={
        'seqlen_kv': 8192, 'num_split': 16, 'block_n': 64,
    })
    assert context.scalar_buffer_values == ()
    assert 'loop_range' not in context.scalar_values
    assert 'n_tiles' not in context.scalar_values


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
