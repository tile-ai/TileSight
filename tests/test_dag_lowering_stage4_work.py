from __future__ import annotations

import json
import unittest
from dataclasses import replace
from math import prod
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


class ScalarMultiplicityContractTest(unittest.TestCase):
    @staticmethod
    def _identity_fixture():
        """One scalar addition has a rank-zero domain: the empty product is 1.

        No loop, launch, or tile axis owns another factor. Build the Work and
        ledger through their real producers, rather than depending on a large
        kernel retaining an incidental scalar operation across refactors.
        """
        from tilesight_for_tilelang.lowering import (
            TileLangSemanticInterpreter,
            WorkDomainOwnership,
        )
        from tilesight_for_tilelang.lowering.topology import (
            SemanticStructuralDeriver,
            _Facts,
        )
        from tilesight_for_tilelang.lowering.work import build_work_multiplicity
        from tilesight_for_tilelang.models import FactSource
        from tilesight_for_tilelang.vnext_schema import (
            VNEXT_SCHEMA_VERSION,
            KernelPlan,
            LogicalDomainFact,
            SemanticOperationFact,
            SemanticRegionFact,
            ValueExpressionFact,
        )

        source = FactSource("semantic_tir", "scalar_multiplicity_fixture")
        occurrence = ("occ:scalar",)
        left = ValueExpressionFact(
            "expr:x", "expr:x", source, occurrence,
            "value", "var:x", "int32", "reference",
        )
        right = replace(left, id="expr:y", stable_id="expr:y", opcode="var:y")
        addition = ValueExpressionFact(
            "expr:add", "expr:add", source, occurrence,
            "value", "add", "int32", "compute", (left.id, right.id),
        )
        domain = LogicalDomainFact(
            "domain:scalar", "domain:scalar", source, occurrence, (), (), "identity",
        )
        operation = SemanticOperationFact(
            "op:scalar", "op:scalar", source, occurrence,
            "arithmetic", "region:scalar", domain_id=domain.id,
            value_root_ids=(addition.id,), side_effect_status="pure",
        )
        region = SemanticRegionFact(
            "region:scalar", "region:scalar", source, occurrence,
            "operation", "region:root", operation_id=operation.id,
        )
        root = SemanticRegionFact(
            "region:root", "region:root", source, occurrence,
            "kernel", None, child_ids=(region.id,),
        )
        semantic = KernelPlan(
            VNEXT_SCHEMA_VERSION, "scalar_fixture", root.id,
            expressions=(left, right, addition), domains=(domain,),
            operations=(operation,), regions=(root, region),
        )
        facts = _Facts(semantic)
        interpreted = (TileLangSemanticInterpreter().interpret(
            operation=operation, facts=facts, domain_ownership=WorkDomainOwnership(()),
        ),)
        topology = SemanticStructuralDeriver().derive(semantic=semantic)
        ledger = build_work_multiplicity(
            semantic=semantic, topology=topology, interpreted=interpreted,
            base=topology.multiplicity,
        )
        return semantic, topology, interpreted, ledger

    def test_scalar_identity_mirror_is_required_and_has_a_real_target(self):
        from tilesight_for_tilelang.lowering import MultiplicityLedger
        from tilesight_for_tilelang.lowering.work import validate_work_multiplicity

        semantic, topology, interpreted, ledger = self._identity_fixture()
        self.assertEqual(interpreted[0].status, "complete")
        self.assertEqual(interpreted[0].work.flops, 1)
        self.assertEqual(dict(interpreted[0].work.attrs)["tl.work.logical_elements"], 1)
        identity_entries = tuple(
            item for item in ledger.entries
            if any(mirror.target_path.endswith(".identity")
                   for mirror in item.representational_mirrors)
        )
        self.assertEqual(len(identity_entries), 1)
        entry = identity_entries[0]
        mirror = entry.representational_mirrors[0]
        self.assertEqual(entry.extent, 1)
        self.assertEqual(mirror.value, 1)
        self.assertTrue(mirror.target_path.endswith(".identity"))
        self.assertEqual(entry.axis_fact_id, semantic.operations[0].id)
        self.assertEqual(
            mirror.source_fact_ids,
            (semantic.operations[0].id, semantic.domains[0].id),
        )

        def validate(candidate):
            return validate_work_multiplicity(
                semantic=semantic, topology=topology, interpreted=interpreted,
                ledger=candidate,
            )

        self.assertEqual(validate(ledger), ())
        missing = f"missing multiplicity mirror {mirror.target_path}"
        missing_identity = MultiplicityLedger(tuple(
            item for item in ledger.entries if item is not entry
        ))
        self.assertIn(missing, validate(missing_identity))
        wrong_target = "work.missing_operation.identity"
        changed = MultiplicityLedger(tuple(
            replace(
                item,
                representational_mirrors=(replace(mirror, target_path=wrong_target),),
            )
            if item is entry else item
            for item in ledger.entries
        ))
        errors = validate(changed)
        self.assertIn(missing, errors)
        self.assertIn(f"multiplicity mirror {wrong_target} has no target", errors)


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
            build_work_multiplicity,
            project_phase_work,
            validate_work_multiplicity,
        )

        manifest = json.loads(
            (
                REPO_ROOT / "docs/manifests/dag-lowering-anchor-manifest-v1.json"
            ).read_text(encoding="utf-8")
        )
        cls.manifest = manifest
        cls.bundles = {}
        cls.topologies = {}
        cls.interpreted = {}
        cls.phase_work = {}
        cls.ledgers = {}
        interpreter = TileLangSemanticInterpreter()
        for case in manifest["cases"]:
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
            cls.ledgers[case["case_id"]] = build_work_multiplicity(
                semantic=bundle.semantic,
                topology=topology,
                interpreted=interpreted,
                base=topology.multiplicity,
            )
            cls.multiplicity_errors = getattr(cls, "multiplicity_errors", {})
            cls.multiplicity_errors[case["case_id"]] = validate_work_multiplicity(
                semantic=bundle.semantic,
                topology=topology,
                interpreted=interpreted,
                ledger=cls.ledgers[case["case_id"]],
            )

    def _operation_work(self, case_id):
        return {item.operation_id: item.work for item in self.interpreted[case_id]}

    def test_four_supported_anchors_have_exact_operation_and_phase_work(self):
        for case_id in (
            "gemm_1024_fp16",
            "attention_persistent_b1_h32_s2048_d128_fp16",
            "reduce_sum_4096x1024_fp16",
            "conv2d_1x1_n1_c128_h64_w64_o256_fp16",
        ):
            with self.subTest(case_id=case_id):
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
            for item in self.interpreted["attention_persistent_b1_h32_s2048_d128_fp16"]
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
            for item in self.interpreted["attention_persistent_b1_h32_s2048_d128_fp16"]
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
        dtype_bytes = {
            "bool": 1,
            "float16": 2,
            "bfloat16": 2,
            "float32": 4,
            "int32": 4,
        }
        proved_broadcast = False
        for item in self.interpreted["attention_persistent_b1_h32_s2048_d128_fp16"]:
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
            elements = attrs["tl.work.logical_elements"]
            proved_broadcast |= any(
                dtype in dtype_bytes and footprint < elements * dtype_bytes[dtype]
                for _kind, _scope, dtype, footprint in footprints
            )
        self.assertTrue(proved_broadcast)

    def test_attention_pointwise_work_matches_independent_manual_formulas(self):
        by_operation = {
            item.operation_id: item
            for item in self.interpreted["attention_persistent_b1_h32_s2048_d128_fp16"]
        }
        expected = {
            # row max: one max and one read/write float32 element per lane
            "operation:0099": (64, 64, 64 * (4 + 4)),
            # exp update: two multiplies, one subtract and one exp2 per lane
            "operation:0100": (64, 64 * 4, 64 * (4 + 4 + 4)),
            # score rescale: same four operations over 64x128, with a row broadcast
            "operation:0101": (
                64 * 128,
                64 * 128 * 4,
                64 * 128 * 4 + 64 * 4 + 64 * 128 * 4,
            ),
            # running-state update: add and multiply, three reads plus one write
            "operation:0103": (64, 64 * 2, 64 * 4 * 4),
        }
        for operation_id, (elements, flops, byte_count) in expected.items():
            with self.subTest(operation_id=operation_id):
                interpreted = by_operation[operation_id]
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

    def test_multiplicity_has_one_owner_per_operation_domain_factor(self):
        for case_id, bundle in self.bundles.items():
            with self.subTest(case_id=case_id):
                entries = self.ledgers[case_id].entries
                owned = {
                    dict(item.slice_spec).get("operation_id")
                    for item in entries
                    if item.applied_multiplier_owner == "work"
                }
                expected = {
                    item.operation_id
                    for item in self.interpreted[case_id]
                    if item.work is not None
                    and (
                        item.work.flops + item.work.bytes > 0
                        or (
                            item.work.kind == "pointwise"
                            and dict(item.work.attrs)["tl.work.logical_elements"] > 0
                        )
                    )
                    and next(
                        operation
                        for operation in bundle.semantic.operations
                        if operation.id == item.operation_id
                    ).domain_id
                    is not None
                }
                self.assertEqual(owned, expected)

    def test_multiplicity_closes_periodic_and_persistent_boundaries(self):
        supported = {
            key: value
            for key, value in self.multiplicity_errors.items()
            if key != "fft_c2c_batch1024_n1024_complex64"
        }
        self.assertFalse(any(supported.values()), supported)
        gemm = self.ledgers["gemm_1024_fp16"].entries
        periodic = tuple(
            item
            for item in gemm
            if item.applied_multiplier_owner == "periodic_iteration"
        )
        self.assertTrue(any(item.extent == 32 for item in periodic))
        self.assertFalse(
            any(item.applied_multiplier_owner == "actor_instances" for item in gemm)
        )
        contraction = next(
            item
            for item in self.interpreted["gemm_1024_fp16"]
            if item.work is not None and item.work.kind == "contraction"
        )
        factors = tuple(
            item.extent
            for item in gemm
            if dict(item.slice_spec).get("operation_id") == contraction.operation_id
            and not dict(item.slice_spec).get("identity")
        )
        self.assertEqual(contraction.work.flops, 2 * prod(factors))

        attention = self.ledgers["attention_persistent_b1_h32_s2048_d128_fp16"].entries
        class_grid = tuple(
            item
            for item in attention
            if dict(item.slice_spec).get("factor") == "outer_assignment"
        )
        finalize = tuple(
            item
            for item in attention
            if dict(item.slice_spec).get("segment") == "finalize"
        )
        middle = tuple(
            item
            for item in attention
            if dict(item.slice_spec).get("segment") == "middle"
        )
        self.assertEqual(len(class_grid), 16)
        self.assertEqual({item.extent for item in class_grid}, {32})
        self.assertEqual(len(finalize), 16)
        self.assertEqual({item.extent for item in finalize}, {1})
        self.assertEqual(len(middle), 14)
        self.assertEqual(sorted(item.extent for item in middle), list(range(1, 15)))

    def test_typed_multiplicity_mirrors_reject_changed_targets(self):
        from tilesight_for_tilelang.lowering import (
            MultiplicityLedger,
            MultiplicityLedgerEntry,
        )
        from tilesight_for_tilelang.lowering.work import validate_work_multiplicity

        case_id = "gemm_1024_fp16"
        semantic = self.bundles[case_id].semantic
        topology = self.topologies[case_id]
        interpreted = self.interpreted[case_id]
        ledger = self.ledgers[case_id]
        self.assertFalse(
            validate_work_multiplicity(
                semantic=semantic,
                topology=topology,
                interpreted=interpreted,
                ledger=ledger,
            )
        )

        descriptor = topology.periodic_descriptors[0]
        changed_descriptors = replace(
            topology,
            periodic_descriptors=(
                replace(
                    descriptor,
                    iteration_semantics=descriptor.iteration_semantics + 1,
                ),
                *topology.periodic_descriptors[1:],
            ),
        )
        self.assertTrue(
            validate_work_multiplicity(
                semantic=semantic,
                topology=changed_descriptors,
                interpreted=interpreted,
                ledger=ledger,
            )
        )

        region_index = next(
            index
            for index, item in enumerate(topology.regions)
            if item.region_id == descriptor.region_id
        )
        region = topology.regions[region_index]
        changed_regions = replace(
            topology,
            regions=(
                *topology.regions[:region_index],
                replace(region, trip_count=region.trip_count + 1),
                *topology.regions[region_index + 1 :],
            ),
        )
        self.assertTrue(
            validate_work_multiplicity(
                semantic=semantic,
                topology=changed_regions,
                interpreted=interpreted,
                ledger=ledger,
            )
        )

        launch = semantic.launch
        self.assertIsNotNone(launch)
        changed_launch = replace(
            semantic,
            launch=replace(launch, grid=(launch.grid[0] + 1, *launch.grid[1:])),
        )
        self.assertTrue(
            validate_work_multiplicity(
                semantic=changed_launch,
                topology=topology,
                interpreted=interpreted,
                ledger=ledger,
            )
        )

        work_entry = next(
            item
            for item in ledger.entries
            if item.applied_multiplier_owner == "work"
            and not dict(item.slice_spec).get("identity")
        )
        slice_spec = dict(work_entry.slice_spec)
        domain_index = next(
            index
            for index, item in enumerate(semantic.domains)
            if item.id == slice_spec["domain_id"]
        )
        domain = semantic.domains[domain_index]
        dimension = slice_spec["dimension"]
        changed_shape = (
            *domain.shape[:dimension],
            domain.shape[dimension] + 1,
            *domain.shape[dimension + 1 :],
        )
        changed_domain = replace(
            semantic,
            domains=(
                *semantic.domains[:domain_index],
                replace(domain, shape=changed_shape),
                *semantic.domains[domain_index + 1 :],
            ),
        )
        errors = validate_work_multiplicity(
            semantic=changed_domain,
            topology=topology,
            interpreted=interpreted,
            ledger=ledger,
        )
        self.assertTrue(
            any("work." in item and "disagrees" in item for item in errors),
            errors,
        )

        factor_without_mirror = replace(work_entry, representational_mirrors=())
        missing_factor_mirror = MultiplicityLedger(
            tuple(
                factor_without_mirror if item is work_entry else item
                for item in ledger.entries
            )
        )
        errors = validate_work_multiplicity(
            semantic=semantic,
            topology=topology,
            interpreted=interpreted,
            ledger=missing_factor_mirror,
        )
        self.assertIn(
            f"missing multiplicity mirror "
            f"{work_entry.representational_mirrors[0].target_path}",
            errors,
        )

        stolen_mirror = MultiplicityLedgerEntry(
            entry_id="mutation.stolen.work.mirror",
            axis_fact_id="mutation:unrelated",
            slice_spec={"mutation": "unrelated"},
            extent=work_entry.extent,
            applied_multiplier_owner="predicate",
            representational_mirrors=work_entry.representational_mirrors,
            proof_evidence_ids=work_entry.proof_evidence_ids,
        )
        reparented_mirror = MultiplicityLedger(
            (
                *(
                    factor_without_mirror if item is work_entry else item
                    for item in ledger.entries
                ),
                stolen_mirror,
            )
        )
        errors = validate_work_multiplicity(
            semantic=semantic,
            topology=topology,
            interpreted=interpreted,
            ledger=reparented_mirror,
        )
        self.assertIn(
            f"multiplicity mirror "
            f"{work_entry.representational_mirrors[0].target_path} "
            "has wrong owner binding",
            errors,
        )

        flipped_owner = replace(work_entry, applied_multiplier_owner="predicate")
        owner_flip_ledger = MultiplicityLedger(
            tuple(
                flipped_owner if item is work_entry else item for item in ledger.entries
            )
        )
        errors = validate_work_multiplicity(
            semantic=semantic,
            topology=topology,
            interpreted=interpreted,
            ledger=owner_flip_ledger,
        )
        self.assertTrue(
            any("wrong owner" in item for item in errors),
            errors,
        )

        for prefix in ("launch.", "nonwork.thread_mapping."):
            launch_entry = next(
                item
                for item in ledger.entries
                if any(
                    mirror.target_path.startswith(prefix)
                    for mirror in item.representational_mirrors
                )
            )
            target_path = launch_entry.representational_mirrors[0].target_path
            missing_launch_mirror = MultiplicityLedger(
                tuple(
                    replace(item, representational_mirrors=())
                    if item is launch_entry
                    else item
                    for item in ledger.entries
                )
            )
            errors = validate_work_multiplicity(
                semantic=semantic,
                topology=topology,
                interpreted=interpreted,
                ledger=missing_launch_mirror,
            )
            self.assertIn(
                f"missing multiplicity mirror {target_path}",
                errors,
            )


if __name__ == "__main__":
    unittest.main()
