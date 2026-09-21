"""CPU-only occurrence, expression-use and FFI identity regressions."""
from __future__ import annotations

import json
import subprocess
import sys
import time
import unittest
from collections.abc import Mapping
from dataclasses import asdict, replace
from unittest.mock import patch

try:
    import tilelang
    from tvm import tirx
except ImportError:
    tirx = None

from tilesight_for_tilelang.model.frontend.occurrence import ObjectIdentity, OccurrenceIndex


class ObjectIdentityTest(unittest.TestCase):
    def test_hash_collision_requires_same_as(self):
        class Wrapper:
            def __init__(self, underlying):
                self.underlying = underlying
            def __hash__(self):
                return 17
            def same_as(self, other):
                return self.underlying == other.underlying

        identity = ObjectIdentity()
        self.assertEqual(identity.intern(Wrapper("a")), 0)
        self.assertEqual(identity.intern(Wrapper("b")), 1)
        self.assertEqual(identity.intern(Wrapper("a")), 0)


@unittest.skipIf(tirx is None, "TileLang is unavailable")
class OccurrenceIndexTest(unittest.TestCase):
    def analyze(self, body, params=(), buffer_map=None):
        from tilesight_for_tilelang.model.frontend.semantic import analyze_semantic_primfunc_vnext
        return analyze_semantic_primfunc_vnext(
            tirx.PrimFunc(params, body, buffer_map=buffer_map or {}),
            kernel_id="occurrence-test", target_arch="sm_90a",
        )

    def test_same_evaluate_and_equal_distinct_evaluates(self):
        shared = tirx.Evaluate(tirx.IntImm("int32", 7))
        for other in (shared, tirx.Evaluate(tirx.IntImm("int32", 7))):
            with self.subTest(shared=shared.same_as(other)):
                _, census, bundle = self.analyze(tirx.SeqStmt([shared, other]))
                records = [o for o in census.occurrences if o.node_type == "Evaluate"]
                operations = bundle.semantic.operations
                self.assertEqual(len(records), 2)
                self.assertEqual([o.source.source_ref for o in operations],
                                 [o.source_path for o in records])
                self.assertEqual(len({o.stable_id for o in operations}), 2)
                self.assertEqual([o.source.extractor_version for o in operations], ["2", "2"])

    def test_shared_store_call_and_load_keep_each_use(self):
        buffer = tirx.decl_buffer((8,), "float32", name="data")
        load = tirx.BufferLoad(buffer, [0])
        call = tirx.exp2(load)
        store = tirx.BufferStore(buffer, call, [1])
        _, census, bundle = self.analyze(tirx.SeqStmt([store, store]),
                                        [buffer.data], {buffer.data: buffer})
        statements = [o.source_path for o in census.occurrences if o.node_type == "BufferStore"]
        self.assertEqual([o.source.source_ref for o in bundle.semantic.operations], statements)
        self.assertEqual([o.source.source_ref for o in bundle.semantic.calls], statements)
        for statement in statements:
            accesses = [a for a in bundle.semantic.accesses if a.source.source_ref == statement]
            self.assertEqual([a.access_kind for a in accesses], ["read", "write"])
        self.assertEqual(len({c.result_expr_ids for c in bundle.semantic.calls}), 2)

    def test_shared_statement_in_branches_and_loop_not_unrolled(self):
        shared = tirx.Evaluate(tirx.IntImm("int32", 7))
        predicate = tirx.Var("condition", "bool")
        branch = tirx.IfThenElse(predicate, shared, shared)
        loop = tirx.For(tirx.Var("i", "int32"), 0, 128, tirx.ForKind.SERIAL, branch)
        block = tirx.SBlock([], [], [], "root", loop)
        root = tirx.SBlockRealize([], tirx.IntImm("bool", 1), block)
        _, census, bundle = self.analyze(root, [predicate])
        self.assertEqual(census.node_type_counts["Evaluate"], 2)
        self.assertEqual(census.node_type_counts["SBlockRealize"], 1)
        self.assertEqual(census.node_type_counts["SBlock"], 1)
        self.assertEqual(census.node_type_counts["For"], 1)
        self.assertEqual(bundle.semantic.loops[0].trip_count, 128)
        control = bundle.semantic.controls[0]
        regions = {r.id: r for r in bundle.semantic.regions}
        self.assertEqual([regions[o.region_id].parent_id for o in bundle.semantic.operations],
                         [control.true_region_id, control.false_region_id])
        self.assertEqual(len({o.occurrence_ids for o in bundle.semantic.operations}), 2)

    def test_cross_wrapper_and_distinct_equal_object_identity(self):
        call = tirx.exp2(tirx.FloatImm("float32", 1))
        shared = tirx.Evaluate(call)
        sequence = tirx.SeqStmt([shared, shared])
        index = OccurrenceIndex(sequence)
        wrapper = sequence.seq[1].value
        self.assertTrue(call.same_as(wrapper))
        self.assertEqual(index.expression_path(call), index.expression_path(wrapper))
        independent = tirx.exp2(tirx.FloatImm("float32", 1))
        self.assertFalse(call.same_as(independent))
        self.assertIsNone(index.expression_path(independent))

    def test_nested_same_calls_and_repeated_argument_slots(self):
        inner = tirx.exp2(tirx.FloatImm("float32", 1))
        outer = tirx.exp2(tirx.Add(inner, inner))
        _, _, bundle = self.analyze(tirx.Evaluate(outer))
        calls = bundle.semantic.calls
        self.assertEqual(len(calls), 3)
        self.assertEqual({c.source.details["expression_use"] for c in calls},
                         {"value", "value.args[0].a", "value.args[0].b"})
        expressions = {e.id: e for e in bundle.semantic.expressions}
        top = next(c for c in calls if c.source.details["expression_use"] == "value")
        argument = expressions[top.argument_expr_ids[0]]
        children = {c.result_expr_ids[0] for c in calls if c is not top}
        self.assertEqual(set(argument.operand_ids), children)
        operation = bundle.semantic.operations[-1]
        self.assertEqual(operation.call_occurrence_id, top.id)

    def test_same_expression_in_store_value_and_index(self):
        buffer = tirx.decl_buffer((8,), "int32", name="data")
        shared = tirx.BufferLoad(buffer, [0])
        _, _, bundle = self.analyze(tirx.BufferStore(buffer, shared, [shared]),
                                    [buffer.data], {buffer.data: buffer})
        reads = [a for a in bundle.semantic.accesses if a.access_kind == "read"]
        self.assertEqual({a.source.details["expression_use"] for a in reads}, {"value", "indices[0]"})
        self.assertEqual(len({a.id for a in reads}), 2)

    def test_variable_rebinding_keeps_context_and_branch_scope(self):
        variable = tirx.Var("v", "float32")
        expression = tirx.exp2(variable)
        shared = tirx.Evaluate(expression)
        body = tirx.SeqStmt([tirx.Bind(variable, tirx.FloatImm("float32", 1)), shared,
                            tirx.Bind(variable, tirx.FloatImm("float32", 2)), shared])
        _, _, bundle = self.analyze(body)
        definitions = bundle.semantic.variable_definitions
        refs = [e for e in bundle.semantic.expressions if e.opcode == "var:v"]
        self.assertEqual(len(definitions), 2)
        self.assertEqual([e.definition_id for e in refs], [d.id for d in definitions])

    def test_shared_effectful_call_is_not_coalesced(self):
        shared = tirx.call_extern("float32", "occurrence_side_effect", tirx.IntImm("int32", 1))
        buffer = tirx.decl_buffer((8,), "float32", name="data")
        body = tirx.BufferStore(buffer, tirx.Add(shared, shared), [0])
        _, _, bundle = self.analyze(body, [buffer.data], {buffer.data: buffer})
        calls = bundle.semantic.calls
        self.assertEqual(len(calls), 2)
        self.assertEqual({c.source.details["expression_use"] for c in calls}, {"value.a", "value.b"})
        effects = [o for o in bundle.semantic.operations if o.kind == "opaque"]
        self.assertEqual({o.call_occurrence_id for o in effects}, {c.id for c in calls})
        self.assertEqual({o.source.details["expression_use"] for o in effects}, {"value.a", "value.b"})

    def test_branch_bindings_do_not_escape_or_cross_branches(self):
        variable = tirx.Var("v", "float32")
        predicate = tirx.Var("p", "bool")
        shared = tirx.Evaluate(tirx.exp2(variable))
        body = tirx.SeqStmt([
            tirx.Bind(variable, tirx.FloatImm("float32", 1)),
            tirx.IfThenElse(predicate, tirx.SeqStmt([
                tirx.Bind(variable, tirx.FloatImm("float32", 2)), shared,
            ]), shared), shared,
        ])
        _, _, bundle = self.analyze(body, [predicate])
        definitions = bundle.semantic.variable_definitions
        refs = [e for e in bundle.semantic.expressions if e.opcode == "var:v"]
        self.assertEqual([e.definition_id for e in refs],
                         [definitions[1].id, definitions[0].id, definitions[0].id])

    def test_extern_repeated_argument_slots_preserve_calls(self):
        inner = tirx.call_extern("int32", "slot_value")
        outer = tirx.call_extern("int32", "outer", inner, inner)
        _, _, bundle = self.analyze(tirx.Evaluate(outer))
        calls = bundle.semantic.calls
        self.assertEqual({c.source.details["expression_use"] for c in calls},
                         {"value", "value.args[1]", "value.args[2]"})
        outer_call = next(c for c in calls if c.callee_identity == "outer")
        self.assertEqual(len(set(outer_call.argument_expr_ids)), 2)

    def test_control_token_slots_preserve_shared_call_uses(self):
        from tilesight_for_tilelang.model.semantics.catalog import surfaces

        inner = tirx.call_extern("int32", "token_value")
        control = tirx.call_extern("int32", "test_control", inner, inner)
        surface = surfaces._surface("TEST.CONTROL.V1", "tirx.call_extern", "control",
                                    external_callee="test_control")
        with patch.dict(surfaces._BY_KEY, {surface.key: surface}):
            _, _, bundle = self.analyze(tirx.Evaluate(control))
        tokens = bundle.semantic.controls[0].token_expr_ids
        calls = [c for c in bundle.semantic.calls if c.callee_identity == "token_value"]
        self.assertEqual({c.source.details["expression_use"] for c in calls},
                         {"value.args[1]", "value.args[2]"})
        self.assertEqual({c.result_expr_ids[0] for c in calls}, set(tokens[1:]))
        self.assertEqual(len(set(tokens[1:])), 2)

    def test_stale_or_swapped_nested_call_payload_is_rejected(self):
        from tilesight_for_tilelang.vnext_schema import validate_kernel_plan_purity
        inner = tirx.call_extern("float32", "inner")
        _, _, bundle = self.analyze(tirx.Evaluate(tirx.call_extern("float32", "outer", inner)))
        plan = bundle.semantic
        operation = plan.operations[-1]
        inner_call = next(c for c in plan.calls if c.callee_identity == "inner")
        mutated = replace(plan, operations=tuple(
            replace(o, call_occurrence_id=inner_call.id) if o.id == operation.id else o
            for o in plan.operations
        ))
        report = validate_kernel_plan_purity(mutated)
        self.assertIn("VNEXT_CALL_PAYLOAD_CONSERVATION_MISMATCH", {d.code for d in report.diagnostics})

    def test_new_index_and_effective_content_match_in_cold_processes(self):
        script = "from tests.test_occurrence_index import cold_projection; cold_projection()"
        results = [subprocess.check_output([sys.executable, "-c", script], text=True) for _ in range(2)]
        self.assertEqual(json.loads(results[0]), json.loads(results[1]))

    def test_compact_dag_growth_and_explicit_expansion_bound(self):
        expression = tirx.Var("x", "int32")
        for _ in range(40):
            expression = tirx.Add(expression, expression)
        start = time.monotonic()
        index = OccurrenceIndex(tirx.Evaluate(expression))
        elapsed = time.monotonic() - start
        self.assertEqual(len(index.expression_paths), 41)
        self.assertEqual(sum(map(len, index.references.values())), 81)
        self.assertLess(elapsed, 5)
        with self.assertRaisesRegex(ValueError, "expression expansion unsupported at body"):
            index.require_bounded_expression_uses()

    def test_many_small_statements_do_not_hit_expression_bound(self):
        shared = tirx.Evaluate(tirx.IntImm("int32", 7))
        index = OccurrenceIndex(tirx.SeqStmt([shared] * 10001))
        self.assertEqual(len(index.statements), 10002)
        index.require_bounded_expression_uses()

    def test_json_roundtrip_positions_and_uses(self):
        from tilesight_for_tilelang.vnext_codec import decode_analysis_plan_bundle, encode_analysis_plan_bundle
        shared = tirx.Evaluate(tirx.exp2(tirx.FloatImm("float32", 1)))
        _, census, bundle = self.analyze(tirx.SeqStmt([shared, shared]))
        positions = [o.source_path for o in census.occurrences]
        uses = [dict(c.source.details) for c in bundle.semantic.calls]
        value = {"positions": positions, "uses": uses}
        self.assertEqual(json.loads(json.dumps(value)), value)
        decoded = decode_analysis_plan_bundle(encode_analysis_plan_bundle(bundle))
        self.assertEqual(bundle, decoded)


def cold_projection():
    test = OccurrenceIndexTest()
    variable = tirx.Var("x", "float32")
    shared = tirx.Evaluate(tirx.exp2(variable))
    _, census, bundle = test.analyze(tirx.SeqStmt([
        tirx.Bind(variable, tirx.FloatImm("float32", 1)), shared, shared,
    ]))
    # Legacy structural stable anchors can differ across processes. Compare
    # every effective fact field and the new locations independently of them.
    def effective(value):
        if isinstance(value, Mapping):
            return {k: effective(v) for k, v in value.items() if k != "stable_id"}
        if isinstance(value, (list, tuple)):
            return [effective(v) for v in value]
        return value
    plan = bundle.semantic
    print(json.dumps({
        "census": effective(asdict(census)),
        "facts": {name: effective([asdict(f) for f in getattr(plan, name)]) for name in
                  ("operations", "expressions", "calls", "accesses", "controls", "variable_definitions")},
    }, sort_keys=True))
