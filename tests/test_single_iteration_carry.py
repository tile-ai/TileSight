"""A source recurrence must not create an extra finite Conv occurrence."""

from __future__ import annotations

import json
import os
import unittest
from pathlib import Path
from types import SimpleNamespace

try:
    import tilelang  # noqa: F401
    import tvm  # noqa: F401

    HAVE_TVM = True
except ImportError:
    HAVE_TVM = False


@unittest.skipUnless(HAVE_TVM, "TileLang TVM is not importable")
@unittest.skipUnless(
    os.environ.get("TILESIGHT_SOURCE_ROOT"), "TileSight source is not configured"
)
class SingleIterationCarryTest(unittest.TestCase):
    def test_conv_source_carry_has_no_extra_finite_occurrence(self):
        from experiments.reproducers.gate_dag_lowering_stage1_semantics import (
            _primfunc,
            _resolve_symbol,
        )
        from tilesight_for_tilelang.api import analyze_semantic_primfunc_vnext
        from tilesight_for_tilelang.model.analysis import build_source_dag
        from tilesight_for_tilelang.model.backends.tilesight.capabilities import (
            load_official_tilesight,
        )
        from tilesight_for_tilelang.model.backends.tilesight.native import (
            _build_recursive_official_ir,
        )
        from tilesight_for_tilelang.model.graph.regions import (
            build_execution_region_plan,
        )
        from tilesight_for_tilelang.model.lowering.topology import (
            SemanticStructuralDeriver,
        )
        from tilesight_for_tilelang.model.work.source import project_source_work

        root = Path(__file__).resolve().parents[1]
        manifest = json.loads(
            (root / "tests/fixtures/historical-baselines/dag-lowering-anchor-manifest-v1.json").read_text()
        )
        case = next(
            item
            for item in manifest["cases"]
            if item["case_id"] == "conv2d_1x1_n1_c128_h64_w64_o256_fp16"
        )
        builder = _resolve_symbol(case["factory_symbol"])(
            *case["factory_args"], **case["factory_kwargs"]
        )
        prim = _primfunc(builder.get_tir(**case["get_tir_kwargs"]))
        _, _, bundle = analyze_semantic_primfunc_vnext(
            prim,
            kernel_id=case["case_id"],
            target_arch=manifest["environment"]["target_arch"],
            specialization=case["get_tir_kwargs"],
        )
        projection = SemanticStructuralDeriver().derive(semantic=bundle.semantic)
        self.assertFalse(projection.periodic_descriptors)
        self.assertEqual(len(projection.carries), 1)
        carry = projection.carries[0]
        contraction = next(
            item for item in projection.phases if item.semantic_kind == "contraction"
        )
        self.assertEqual(
            (carry.source_phase_id, carry.target_phase_id), (contraction.phase_id,) * 2
        )
        self.assertEqual(carry.iteration_distance, 1)
        semantic_carry = next(
            item
            for item in bundle.semantic.carries
            if any(
                item.id in evidence.semantic_fact_ids
                for evidence in projection.evidence.records
                if evidence.evidence_id in carry.evidence_ids
            )
        )
        loop = next(
            item for item in bundle.semantic.loops if item.id == semantic_carry.loop_id
        )
        self.assertEqual(loop.trip_count, 1)
        self.assertEqual(semantic_carry.iteration_distance, 1)
        self.assertEqual(
            semantic_carry.source_write_access_ids,
            semantic_carry.target_read_access_ids,
        )
        access_ids = set(semantic_carry.source_write_access_ids)
        self.assertTrue(access_ids)
        access_by_id = {item.id: item for item in bundle.semantic.accesses}
        self.assertTrue(
            all(access_by_id[item].access_kind == "read_write" for item in access_ids)
        )
        operation = next(
            item
            for item in bundle.semantic.operations
            if item.id in contraction.operation_ids
        )
        self.assertTrue(access_ids.issubset(operation.access_ids))

        loaded = load_official_tilesight()
        periodic = loaded.modules["tilesight.fused_op_pipeline_wave.periodic_schedule"]
        native = loaded.modules["tilesight.tilesight_new_api.native_executor"]
        # Unit timings isolate graph/count behavior from hardware cost binding.
        phases = tuple(
            periodic.Phase(item.phase_id, 1e-6) for item in projection.phases
        )
        dependencies = tuple(
            periodic.Dependency(
                item.source_phase_id, item.target_phase_id, item.iteration_distance
            )
            for item in projection.dependencies
        )
        recurrence = periodic.Dependency(
            carry.source_phase_id, carry.target_phase_id, carry.iteration_distance
        )
        witness = SimpleNamespace(resource_orders={})
        with_carry = native._finite_periodic_boundary(
            periodic.PeriodicDAG(
                phases=phases, dependencies=dependencies + (recurrence,)
            ),
            1,
            witness,
            phases[0].name,
        )
        without_carry = native._finite_periodic_boundary(
            periodic.PeriodicDAG(phases=phases, dependencies=dependencies),
            1,
            witness,
            phases[0].name,
        )
        self.assertEqual(with_carry, without_carry)
        self.assertEqual(with_carry.event_count, len(phases))
        self.assertEqual(
            with_carry.constraint_count,
            sum(item.iteration_distance == 0 for item in dependencies),
        )

        source = build_source_dag(
            prim, kernel_id=case["case_id"], specialization=case["get_tir_kwargs"]
        )
        plan = build_execution_region_plan(source)
        work_phases = {
            item.phase_id: item for item in project_source_work(source).phases
        }
        ir = loaded.modules["tilesight.tilesight_new_api.ir"]
        kernel_ir, region_ir, _, bindings = _build_recursive_official_ir(
            source,
            plan,
            work_phases,
            {key: ir.Timing(1e-6) for key in work_phases},
            SimpleNamespace(status="not_applicable", loops=()),
            loaded,
            launch_grid=source.bundle.semantic.launch.grid,
            launch_block=source.bundle.semantic.launch.block,
            residency=1,
        )
        result = native.evaluate_region(kernel_ir, region_ir)

        def leaves(node):
            if node.kind == "phase":
                return [node.name]
            return [name for child in node.children for name in leaves(child)]

        actual = leaves(result)
        self.assertEqual(len(actual), 8)
        self.assertEqual(len(set(actual)), len(actual))
        self.assertCountEqual(
            actual, [item.occurrence_id.replace(":", ".") for item in bindings]
        )
        self.assertEqual(len({item.source_phase_id for item in bindings}), 8)
        resolved_contraction = source.graph.carries[0].source_phase_id
        self.assertEqual(
            sum(item.source_phase_id == resolved_contraction for item in bindings), 1
        )


if __name__ == "__main__":
    unittest.main()
