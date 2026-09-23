from __future__ import annotations

import json
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

try:
    import tilelang  # noqa: F401
    import tvm  # noqa: F401

    HAVE_TVM = True
except ImportError:
    HAVE_TVM = False


REPO_ROOT = Path(__file__).resolve().parents[1]


class PointwiseAddressProjectionContractTest(unittest.TestCase):
    @staticmethod
    def _facts(
        *,
        opcode: str,
        axis_names: tuple[str, ...] = ("i",),
        scope: str = "global",
    ):
        def expression(
            expression_id,
            expression_opcode,
            *,
            operands=(),
            literal=None,
            expression_class="compute",
            dtype="int32",
        ):
            return SimpleNamespace(
                id=expression_id,
                root_kind="address",
                opcode=expression_opcode,
                dtype=dtype,
                expression_class=expression_class,
                operand_ids=operands,
                literal=literal,
                definition_id=None,
            )

        expressions = {
            "var:i": expression("var:i", "var:i", expression_class="reference"),
            "literal:0": expression(
                "literal:0", "literal", literal=0, expression_class="literal"
            ),
            "literal:2": expression(
                "literal:2", "literal", literal=2, expression_class="literal"
            ),
        }
        root_id = "var:i"
        if opcode.startswith("cast_"):
            root_id = f"root:{opcode}"
            expressions[root_id] = expression(
                root_id,
                "cast",
                operands=("var:i",),
                expression_class="cast",
                dtype=opcode.removeprefix("cast_"),
            )
        elif opcode != "identity":
            root_id = f"root:{opcode}"
            expressions[root_id] = expression(
                root_id,
                "mul" if opcode == "mul_zero" else opcode,
                operands=(
                    "var:i",
                    "literal:0" if opcode == "mul_zero" else "literal:2",
                ),
            )
        axis_ids = tuple(f"axis:{index}" for index in range(len(axis_names)))
        axes = {
            axis_id: SimpleNamespace(id=axis_id, name=name, extent=8)
            for axis_id, name in zip(axis_ids, axis_names, strict=True)
        }
        access = SimpleNamespace(
            id="access:0",
            buffer_id="buffer:0",
            access_kind="read",
            index_root_ids=(root_id,),
            region_shape=(1,),
            enclosing_axis_ids=axis_ids,
            value_root_id=None,
        )
        domain = SimpleNamespace(
            id="domain:i", axis_ids=axis_ids, shape=tuple(8 for _ in axis_ids)
        )
        return (
            SimpleNamespace(
                semantic=SimpleNamespace(axes=tuple(axes.values())),
                domains={domain.id: domain},
                buffers={
                    "buffer:0": SimpleNamespace(
                        id="buffer:0", shape=(8,), dtype="float32", scope=scope
                    )
                },
                accesses={"access:0": access},
                expressions=expressions,
            ),
            SimpleNamespace(access_ids=("access:0",)),
            axis_ids,
        )

    def _footprint(self, *, opcode, axis_names=("i",)):
        from tilesight_for_tilelang.lowering.work import (
            _projected_pointwise_footprint,
        )

        facts, operation, axis_ids = self._facts(opcode=opcode, axis_names=axis_names)
        return _projected_pointwise_footprint(operation, facts, {}, axis_ids)

    def test_affine_injective_address_maps_are_counted_once(self):
        for opcode in ("identity", "mul", "cast_int64"):
            with self.subTest(opcode=opcode):
                self.assertEqual(
                    self._footprint(opcode=opcode),
                    (32, 0, (("read", "global", "float32", 32),)),
                )

    def test_noninjective_address_maps_count_logical_requests(self):
        for opcode in ("mod", "floordiv", "mul_zero", "cast_int8"):
            with self.subTest(opcode=opcode):
                self.assertEqual(
                    self._footprint(opcode=opcode),
                    (32, 0, (("read", "global", "float32", 32),)),
                )

    def test_nested_work_axes_count_each_logical_occurrence(self):
        self.assertEqual(
            self._footprint(opcode="identity", axis_names=("i", "i")),
            (256, 0, (("read", "global", "float32", 256),)),
        )

    def test_compute_facet_and_access_consumer_are_independent(self):
        from tilesight_for_tilelang.lowering import (
            PhaseTopologyCostContext,
            PhaseWorkProjection,
            TileLangSemanticInterpreter,
            WorkDomainOwnership,
            builtin_work_component_registry,
        )

        def interpret(scope, value_opcode=None):
            facts, _operation, _axis_ids = self._facts(opcode="mod", scope=scope)
            operation = SimpleNamespace(
                id="operation:pointwise",
                kind="elementwise",
                domain_id="domain:i",
                access_ids=("access:0",),
                value_root_ids=(),
                primitive_payload=None,
                call_identity=None,
                primitive_identity=None,
            )
            if value_opcode is not None:
                from tests.test_vnext_phase0_contracts import _valid_bundle
                from tilesight_for_tilelang.vnext_schema import FloatLiteralFact

                literal = replace(
                    _valid_bundle().semantic.expressions[0],
                    id="value:literal", root_kind="value", dtype="float32",
                    expression_class="literal", opcode="floatimm",
                    operand_ids=(),
                    literal=FloatLiteralFact("float32", "finite", "3f800000", "1.0"),
                )
                root = replace(
                    literal, id="value:root", expression_class="compute",
                    opcode=value_opcode, literal=None,
                    operand_ids=(literal.id,) * (2 if value_opcode == "add" else 1),
                )
                facts.expressions.update({literal.id: literal, root.id: root})
                operation.value_root_ids = (root.id,)
            # The compute interpreter now consumes the explicit definition
            # contract, even when this access-only fixture has no definitions.
            facts.semantic.expressions = tuple(facts.expressions.values())
            facts.semantic.variable_definitions = ()
            facts.semantic.operations = (operation,)
            facts.semantic.controls = ()
            facts.semantic.accesses = tuple(facts.accesses.values())
            facts.semantic.buffers = tuple(facts.buffers.values())
            facts.semantic.calls = ()
            facts.semantic.loops = ()
            facts.semantic.annotations = ()
            facts.semantic.layouts = ()
            facts.accesses["access:0"].predicate_expr_id = None
            return TileLangSemanticInterpreter().interpret(
                operation=operation,
                facts=facts,
                domain_ownership=WorkDomainOwnership(()),
            )

        context = PhaseTopologyCostContext(
            phase_id="phase:pointwise",
            semantic_threads=128,
            pipeline_stages="not_applicable",
            dependency_pattern=(),
            evidence_ids=(),
        )
        registry = builtin_work_component_registry()
        local = interpret("fragment")
        self.assertEqual((local.status, local.access.status), ("complete", "complete"))
        self.assertEqual(local.complete_facets, frozenset({"compute", "access"}))
        self.assertEqual(
            registry.select(
                projection=PhaseWorkProjection(context.phase_id, local.work, (local,)),
                topology_context=context,
            ).status,
            "complete",
        )

        direct_global = interpret("global")
        self.assertEqual((direct_global.status, direct_global.access.status), ("complete", "complete"))
        self.assertTrue(direct_global.access.value.has_global_access)
        self.assertEqual(
            registry.select(
                projection=PhaseWorkProjection(
                    context.phase_id, direct_global.work, (direct_global,)
                ),
                topology_context=context,
            ).status,
            "complete",
        )

        direct_shared = interpret("shared")
        self.assertEqual(
            registry.select(
                projection=PhaseWorkProjection(
                    context.phase_id, direct_shared.work, (direct_shared,)
                ),
                topology_context=context,
            ).status,
            "complete",
        )

        scalar_state = interpret("scalar_state")
        self.assertEqual(
            registry.select(
                projection=PhaseWorkProjection(
                    context.phase_id, scalar_state.work, (scalar_state,)
                ),
                topology_context=context,
            ).status,
            "complete",
        )

        reuse_keys = {
            "tl.work.expression_reuse_policy",
            "tl.work.expression_reuse_map",
            "tl.work.expression_reuse_assumption",
        }
        for opcode, suffix in (("add", "cuda"), ("exp", "cuda_sfu")):
            with self.subTest(opcode=opcode):
                interpreted = interpret("fragment", opcode)
                attrs = dict(interpreted.work.attrs)
                self.assertTrue(reuse_keys <= attrs.keys())

                def select_with_attrs(values):
                    work = replace(interpreted.work, attrs=values)
                    alternative = replace(
                        interpreted, compute=replace(interpreted.compute, value=work)
                    )
                    return registry.select(
                        projection=PhaseWorkProjection(context.phase_id, work, (alternative,)),
                        topology_context=context,
                    )

                selected = select_with_attrs(attrs)
                self.assertEqual(selected.status, "complete")
                self.assertEqual(selected.binding.component_id, f"tilelang.pointwise.{suffix}.v1")
                stripped = {key: value for key, value in attrs.items() if key not in reuse_keys}
                changed = {
                    **attrs,
                    "tl.work.expression_reuse_policy": "audit-variant",
                    "tl.work.expression_reuse_map": (),
                    "tl.work.expression_reuse_assumption": "different audit wording",
                }
                for evidence_attrs in (stripped, changed):
                    variant = select_with_attrs(evidence_attrs)
                    self.assertEqual(variant.status, "complete")
                    self.assertEqual(variant.binding.calibration_key_fields, selected.binding.calibration_key_fields)
                self.assertFalse(reuse_keys & dict(selected.binding.calibration_key_fields).keys())
                unknown = select_with_attrs({**attrs, "tl.work.unknown_attribute": True})
                self.assertEqual(unknown.status, "unsupported")

    def test_atomic_is_projected_as_explicit_ideal_issue_work(self):
        from tilesight_for_tilelang.lowering import (
            TileLangSemanticInterpreter,
            WorkDomainOwnership,
        )

        operation = SimpleNamespace(
            id="operation:atomic",
            kind="atomic",
            domain_id=None,
            access_ids=(),
            value_root_ids=(),
            primitive_payload=None,
            call_identity="tl.tileop.atomic_add",
            primitive_identity="tl.tileop.atomic_add",
        )
        facts = SimpleNamespace(
            semantic=SimpleNamespace(axes=()),
            domains={},
            buffers={},
            accesses={},
            expressions={},
        )
        interpreted = TileLangSemanticInterpreter().interpret(
            operation=operation,
            facts=facts,
            domain_ownership=WorkDomainOwnership(()),
        )
        self.assertEqual(interpreted.status, "complete")
        self.assertEqual(interpreted.work.kind, "pointwise")
        self.assertEqual(interpreted.work.flops, 1)
        self.assertEqual(
            dict(interpreted.work.attrs)["tl.work.assumption"],
            "ideal_atomic_without_contention",
        )


class WorkDomainOwnershipContractTest(unittest.TestCase):
    def test_one_axis_can_be_owned_by_disjoint_slices(self):
        from tilesight_for_tilelang.lowering import (
            WorkAxisOwnership,
            WorkDomainOwnership,
        )

        ownership = WorkDomainOwnership(
            (
                WorkAxisOwnership(
                    "axis:i",
                    (("kind", "range"), ("start", 0), ("stop", 4)),
                    4,
                    "periodic_iteration",
                    ("loop:first",),
                ),
                WorkAxisOwnership(
                    "axis:i",
                    (("kind", "range"), ("start", 4), ("stop", 8)),
                    4,
                    "predicate",
                    ("control:last",),
                ),
            )
        )
        self.assertEqual(len(ownership.axes), 2)
        self.assertFalse(ownership.lifted_axis_ids)

    def test_duplicate_axis_slice_is_rejected(self):
        from tilesight_for_tilelang.lowering import (
            WorkAxisOwnership,
            WorkDomainOwnership,
        )

        first = WorkAxisOwnership(
            "axis:i",
            (("kind", "range"), ("start", 0), ("stop", 4)),
            4,
            "periodic_iteration",
            ("loop:first",),
        )
        with self.assertRaises(ValueError):
            WorkDomainOwnership((first, replace(first, owner="predicate")))

    def test_partial_slice_intersection_fails_closed_in_interpreter(self):
        from tilesight_for_tilelang.lowering import (
            TileLangSemanticInterpreter,
            WorkAxisOwnership,
            WorkDomainOwnership,
        )

        operation = SimpleNamespace(
            id="operation:pointwise",
            kind="elementwise",
            domain_id="domain:i",
            access_ids=(),
            value_root_ids=(),
            primitive_payload=None,
        )
        facts = SimpleNamespace(
            domains={"domain:i": SimpleNamespace(axis_ids=("axis:i",))},
            accesses={},
        )
        ownership = WorkDomainOwnership(
            (
                WorkAxisOwnership(
                    "axis:i",
                    (("kind", "range"), ("start", 0), ("stop", 4)),
                    4,
                    "periodic_iteration",
                    ("loop:first",),
                ),
            )
        )
        interpreted = TileLangSemanticInterpreter().interpret(
            operation=operation,
            facts=facts,
            domain_ownership=ownership,
        )
        self.assertEqual(interpreted.status, "unsupported")
        self.assertEqual(
            interpreted.diagnostics[0].code,
            "DAG_WORK_DOMAIN_SLICE_UNSUPPORTED",
        )


@unittest.skipUnless(HAVE_TVM, "TileLang TVM is not importable")
class DagLoweringStage4WorkTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from experiments.reproducers.gate_dag_lowering_stage1_semantics import (
            _primfunc,
            _resolve_symbol,
        )
        from tilesight_for_tilelang.api import analyze_semantic_primfunc_vnext
        from tilesight_for_tilelang.lowering.topology import (
            SemanticStructuralDeriver,
            _Facts,
        )
        from tilesight_for_tilelang.lowering.work import (
            TileLangSemanticInterpreter,
            build_work_domain_ownership,
            project_phase_work,
        )

        manifest = json.loads(
            (
                REPO_ROOT / "tests/fixtures/historical-baselines/dag-lowering-anchor-manifest-v1.json"
            ).read_text(encoding="utf-8")
        )
        cls.manifest = manifest
        cls.bundles = {}
        cls.topologies = {}
        cls.interpreted = {}
        cls.phase_work = {}
        interpreter = TileLangSemanticInterpreter()
        for case in manifest["cases"]:
            if case["case_id"] == "attention_persistent_b1_h32_s2048_d128_fp16":
                from tests.persistent_source_fixture import persistent_source_analysis

                cls.persistent = persistent_source_analysis()
                prim_func = cls.persistent.prim
            else:
                builder = _resolve_symbol(case["factory_symbol"])(
                    *case["factory_args"], **case["factory_kwargs"]
                )
                prim_func = _primfunc(builder.get_tir(**case["get_tir_kwargs"]))
            _snapshot, _census, bundle = analyze_semantic_primfunc_vnext(
                prim_func,
                kernel_id=case["case_id"],
                target_arch=manifest["environment"]["target_arch"],
                specialization=case["get_tir_kwargs"],
            )
            facts = _Facts(bundle.semantic)
            topology = SemanticStructuralDeriver().derive(semantic=bundle.semantic)
            interpreted = interpreter.interpret_all(
                facts=facts,
                domain_ownership=build_work_domain_ownership(
                    semantic=bundle.semantic, topology=topology
                ),
            )
            phase_work, diagnostics = project_phase_work(
                topology=topology, interpreted=interpreted
            )
            cls.bundles[case["case_id"]] = bundle
            cls.topologies[case["case_id"]] = topology
            cls.interpreted[case["case_id"]] = interpreted
            cls.phase_work[case["case_id"]] = (phase_work, diagnostics)

    def _operation_work(self, case_id):
        return {item.operation_id: item.work for item in self.interpreted[case_id]}

    def _attention_pointwise_examples(self):
        """Locate the first consumer-2 softmax by source expression, not op ordinal."""
        from tilesight_for_tilelang.model.queries.semantics import SourceSemanticIndex
        from tilesight_for_tilelang.model.semantics.literals import float_literal_from_value

        semantic = self.persistent.source.bundle.semantic
        index = SourceSemanticIndex(semantic)
        buffers = {b.id: b for b in semantic.buffers}
        interpreted = {w.operation_id: w for w in self.persistent.work.interpreted_operations}
        candidates = {key: [] for key in ("row_max", "exp_update", "score_rescale", "running_state")}
        guard_bits = float_literal_from_value(-1e38, "float32").raw_bits_hex
        for op in semantic.operations:
            item = interpreted[op.id]
            if item.work is None or item.work.kind != "pointwise":
                continue
            first = False
            for condition, expected in index.branch_conditions[op.region_id]:
                expression = index.expressions[condition]
                first |= bool(expected and expression.opcode == "eq"
                    and any(index.expressions[e].literal == 0 for e in expression.operand_ids)
                    and any(index.axes[a].kind in {"serial", "unrolled"}
                            for a in index.values.bound_axis_ids((condition,))))
            if not first:
                continue
            accesses = [index.accesses[a] for a in op.access_ids]
            reads = {buffers[a.buffer_id].name for a in accesses if a.access_kind in {"read", "read_write"}}
            writes = {buffers[a.buffer_id].name for a in accesses if a.access_kind in {"write", "read_write"}}
            roots = (*op.value_root_ids, *(a.value_root_id for a in accesses if a.value_root_id))
            nodes = {e for root in roots for e in index.values.value_dependencies(root)}
            opcodes = {index.expressions[e].opcode for e in nodes}
            has_exp = any(code.endswith("exp2") for code in opcodes)
            if (writes == {"sm_2"} and reads == {"sm_2"}
                    and any(getattr(index.expressions[e].literal, "raw_bits_hex", None) == guard_bits
                            for e in nodes)):
                candidates["row_max"].append(item)
            if writes == {"ss_2"} and reads == {"smp_2", "sm_2"} and has_exp:
                candidates["exp_update"].append(item)
            if writes == {"acc_s_2"} and reads == {"acc_s_2", "sm_2"} and has_exp:
                candidates["score_rescale"].append(item)
            if writes == {"ls_2"} and reads == {"ls_2", "ss_2", "ssum_2"}:
                candidates["running_state"].append(item)
        for label, items in candidates.items():
            self.assertEqual(len(items), 1, (label, [item.operation_id for item in items]))
        return {label: items[0] for label, items in candidates.items()}

    def test_four_supported_anchors_have_exact_operation_and_phase_work(self):
        for case_id in (
            "gemm_1024_fp16",
            "attention_persistent_b1_h32_s2048_d128_fp16",
            "reduce_sum_4096x1024_fp16",
            "conv2d_1x1_n1_c128_h64_w64_o256_fp16",
        ):
            with self.subTest(case_id=case_id):
                if case_id == "attention_persistent_b1_h32_s2048_d128_fp16":
                    result = self.persistent
                    self.assertTrue(all(item.status == "complete" for item in result.work.interpreted_operations))
                    self.assertEqual({p.phase_id for p in result.work.phases}, {p.id for p in result.source.graph.phases})
                    self.assertEqual({c.phase_id for c in result.coverage}, {p.id for p in result.source.graph.phases})
                    self.assertEqual(result.data.status, "complete")
                    self.assertEqual(result.census.status, "complete")
                    self.assertEqual(len(result.census.ctas), 132)
                    continue
                self.assertTrue(
                    all(item.status == "complete" for item in self.interpreted[case_id])
                )
                phase_work, diagnostics = self.phase_work[case_id]
                self.assertFalse(diagnostics)
                self.assertEqual(
                    set(phase_work), set(self.topologies[case_id].phase_ids)
                )

    def test_gemm_and_conv_contraction_flops_match_manual_formula(self):
        for case_id, expected in (
            ("gemm_1024_fp16", 2 * 128 * 128 * 32),
            ("conv2d_1x1_n1_c128_h64_w64_o256_fp16", 2 * 64 * 128 * 128),
        ):
            works = self._operation_work(case_id)
            contractions = [
                item for item in works.values() if item.kind == "contraction"
            ]
            self.assertEqual(len(contractions), 1)
            self.assertEqual(contractions[0].flops, expected)
            self.assertEqual(contractions[0].bytes, 0)

    def test_attention_tma_gemm_and_reduction_work_match_manual_formula(self):
        works = tuple(
            item.work
            for item in self.persistent.work.interpreted_operations
            if item.work is not None
        )
        tma = [
            item for item in works if dict(item.attrs).get("tl.work.engine") == "tma"
        ]
        contractions = [item for item in works if item.kind == "contraction"]
        reductions = [item for item in works if item.kind == "reduction"]
        self.assertTrue(tma)
        self.assertEqual({item.bytes for item in tma}, {64 * 128 * 2, 128 * 128 * 2})
        self.assertEqual({item.flops for item in contractions}, {2 * 64 * 128 * 128})
        self.assertEqual({item.flops for item in reductions}, {64 * 127})
        # Independent full-domain source formula, not the raw outer-loop bound:
        # 256 valid assignments, two queries each, paired KV lengths 1..16.
        kv_iterations = sum(m + 1 + 16 - m for _w in range(32) for m in range(8))
        self.assertEqual(kv_iterations, 4352)
        counts = {}
        for row in self.persistent.census.ctas:
            for phase, count in row.phase_counts:
                counts[phase] = counts.get(phase, 0) + count
        tensor_count = tensor_flops = 0
        read_by_tensor = {"q": 0, "k": 0, "v": 0}
        semantic = self.persistent.source.bundle.semantic
        operations = {o.id: o for o in semantic.operations}
        accesses = {a.id: a for a in semantic.accesses}
        buffers = {b.id: b for b in semantic.buffers}
        for phase in self.persistent.work.phases:
            for item in phase.operations:
                count = counts.get(phase.phase_id, 0)
                if item.work.kind == "contraction":
                    tensor_count += count
                    tensor_flops += count * item.work.flops
                if dict(item.work.attrs).get("tl.work.engine") == "tma":
                    names = {buffers[accesses[a].buffer_id].name for a in operations[item.operation_id].access_ids
                             if accesses[a].access_kind == "read" and buffers[accesses[a].buffer_id].scope == "global"}
                    for name in names & read_by_tensor.keys():
                        read_by_tensor[name] += count * item.work.bytes
        self.assertEqual(tensor_count, 4 * kv_iterations)
        self.assertEqual(tensor_flops, 4 * kv_iterations * 2 * 64 * 128 * 128)
        self.assertEqual(read_by_tensor, {"q": 2 * 512 * 64 * 128 * 2,
                                         "k": kv_iterations * 128 * 128 * 2,
                                         "v": kv_iterations * 128 * 128 * 2})

    def test_reduce_combine_count_is_not_full_domain_size(self):
        works = self._operation_work("reduce_sum_4096x1024_fp16")
        reduction = next(item for item in works.values() if item.kind == "reduction")
        self.assertEqual(reduction.flops, 8 * (1024 - 1))
        attrs = dict(reduction.attrs)
        self.assertEqual(attrs["tl.work.reduced_elements"], 8 * 1024)
        self.assertEqual(attrs["tl.work.output_elements"], 8)

    def test_reduce_pointwise_casts_include_finite_loop_work_and_bytes(self):
        projections = tuple(
            item
            for item in self.interpreted["reduce_sum_4096x1024_fp16"]
            if item.work is not None and item.work.kind == "pointwise"
        )
        by_elements = {
            dict(item.work.attrs)["tl.work.logical_elements"]: item
            for item in projections
        }
        self.assertEqual(set(by_elements), {8, 8 * 1024})
        self.assertEqual(by_elements[8 * 1024].work.flops, 8 * 1024)
        self.assertEqual(by_elements[8 * 1024].work.bytes, 0)
        self.assertEqual(by_elements[8 * 1024].access.value.read_bytes, 8 * 1024 * 2)
        self.assertEqual(by_elements[8 * 1024].access.value.write_bytes, 8 * 1024 * 4)
        self.assertEqual(by_elements[8].work.flops, 8)
        self.assertEqual(by_elements[8].work.bytes, 0)
        self.assertEqual(by_elements[8].access.value.read_bytes, 8 * 4)
        self.assertEqual(by_elements[8].access.value.write_bytes, 8 * 2)

    def test_pointwise_histogram_is_typed_and_domain_scaled(self):
        works = tuple(
            item.work
            for item in self.persistent.work.interpreted_operations
            if item.work is not None and item.work.kind == "pointwise"
        )
        self.assertTrue(any(dict(item.attrs)["tl.work.has_sfu"] for item in works))
        for work in works:
            attrs = dict(work.attrs)
            histogram = dict(attrs["tl.work.operation_histogram"])
            self.assertEqual(
                work.flops, sum(histogram.values()) - histogram.get("assignment", 0)
            )
            self.assertTrue(
                all(len(item) == 4 for item in attrs["tl.work.expression_signature"])
            )

    def test_attention_pointwise_bytes_use_unique_address_projection(self):
        """Access facets carry logical requests; broadcast is not a byte discount."""
        for item in self.persistent.work.interpreted_operations:
            work = item.work
            if work is None or work.kind != "pointwise":
                continue
            attrs = dict(work.attrs)
            projection = item.access.value
            self.assertEqual(item.access.status, "complete")
            footprints = projection.access_footprints
            reads = sum(
                record[3]
                for record in footprints
                if record[0] in {"read", "read_write", "atomic"}
            )
            writes = sum(
                record[3]
                for record in footprints
                if record[0] in {"write", "read_write", "atomic"}
            )
            self.assertEqual(projection.read_bytes, reads)
            self.assertEqual(projection.write_bytes, writes)
            self.assertEqual(work.bytes, 0)
        score = self._attention_pointwise_examples()["score_rescale"]
        self.assertEqual(score.access.value.read_bytes, 2 * 64 * 128 * 4)
        self.assertEqual(score.access.value.write_bytes, 64 * 128 * 4)
        # The source row is only 64 fp32 values, but each of 8192 points issues
        # its read. Unique-address/reuse information belongs to the cache layer.
        row = next(b for b in self.persistent.source.bundle.semantic.buffers if b.name == "sm_2")
        self.assertEqual(row.shape, (64,))

    def test_attention_pointwise_work_matches_independent_manual_formulas(self):
        examples = self._attention_pointwise_examples()
        expected = {
            # row max: one max and one read/write float32 element per lane
            "row_max": (64, 64, 64 * (4 + 4)),
            # exp update: two multiplies, one subtract and one exp2 per lane
            "exp_update": (64, 64 * 4, 64 * (4 + 4 + 4)),
            # score rescale: same four operations over 64x128, with a row broadcast
            "score_rescale": (
                64 * 128,
                64 * 128 * 4,
                64 * 128 * (4 + 4 + 4),
            ),
            # running-state update: add and multiply, three reads plus one write
            "running_state": (64, 64 * 2, 64 * 4 * 4),
        }
        for label, (elements, flops, byte_count) in expected.items():
            with self.subTest(expression=label):
                interpreted = examples[label]
                operation_id = interpreted.operation_id
                self.assertEqual(interpreted.status, "complete")
                self.assertEqual(interpreted.evidence.operation_ids, (operation_id,))
                self.assertIn(operation_id, interpreted.evidence.semantic_fact_ids)
                self.assertEqual(interpreted.work.kind, "pointwise")
                self.assertEqual(interpreted.work.flops, flops)
                self.assertEqual(interpreted.work.bytes, 0)
                attrs = dict(interpreted.work.attrs)
                self.assertEqual(attrs["tl.work.logical_elements"], elements)
                self.assertEqual(
                    interpreted.access.value.read_bytes
                    + interpreted.access.value.write_bytes,
                    byte_count,
                )

    def test_multiplicity_closes_periodic_and_persistent_boundaries(self):
        # Mirror/domain/grid/owner mutations now exercise the formal source
        # accounting contract in test_source_accounting_legacy_migration.py.
        # Retain this real GEMM's independent 1024/32 = 32 loop boundary.
        descriptors = self.topologies["gemm_1024_fp16"].periodic_descriptors
        self.assertTrue(any(item.iteration_semantics == 32 for item in descriptors))

        result = self.persistent
        entries = result.work.multiplicity.entries
        self.assertEqual(len(entries), len({e.axis_fact_id for e in entries}))
        self.assertEqual({e.axis_fact_id for e in entries}, {a.id for a in result.source.bundle.semantic.axes})
        temporal = set(result.census.externally_iterated_axis_ids)
        self.assertEqual({e.axis_fact_id for e in entries if e.applied_multiplier_owner == "persistent_assignment"}, temporal)
        self.assertFalse(any(e.applied_multiplier_owner == "work" and e.axis_fact_id in temporal for e in entries))
        owners = [op for phase in result.work.phases for op in phase.operation_ids]
        self.assertEqual(len(owners), len(set(owners)))
        selected = next(row for row in result.census.ctas if row.coordinates == result.census.selected_coordinates)
        actual = {phase: sum(n.workload_owner and n.source_phase_id == phase for n in result.projection.instances)
                  for phase, _count in selected.phase_counts}
        self.assertEqual(actual, dict(selected.phase_counts))



if __name__ == "__main__":
    unittest.main()
