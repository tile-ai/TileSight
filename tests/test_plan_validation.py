from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import sys
import unittest


REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))


class PlanValidationTest(unittest.TestCase):
    def test_stable_identity_is_independent_of_discovery_order(self):
        from tilesight_for_tilelang.identity import stable_plan_id

        fingerprints = (
            {"op": "tl.tileop.copy", "src": "A", "dst": "A_shared"},
            {"op": "tl.tileop.gemm", "lhs": "A_shared", "rhs": "B_shared"},
        )
        forward = {
            item["op"]: stable_plan_id("operation", item, parent_ids=("loop:ko",))
            for item in fingerprints
        }
        reverse = {
            item["op"]: stable_plan_id("operation", item, parent_ids=("loop:ko",))
            for item in reversed(fingerprints)
        }
        self.assertEqual(forward, reverse)

    def test_gemm_schedule_keeps_source_boundary_and_finite_anchor(self):
        from experiments.reproducers.profile_handwritten_gemm_plan_new_api import (
            build_semantic_gemm_plan,
        )
        from tilesight_for_tilelang.gemm_schedule import build_gemm_schedule_plan

        schedule = build_gemm_schedule_plan(build_semantic_gemm_plan(132))
        self.assertEqual(
            schedule.periodic_loops[0].id,
            schedule.root_region.children[0].periodic_axis.loop_id,
        )
        self.assertEqual(
            schedule.root_region.children[0].periodic_axis.boundary_anchor_phase_id,
            "mma",
        )
        self.assertEqual(
            [item.id for item in schedule.standalone_phases],
            ["boundary_op_003"],
        )
        self.assertEqual(schedule.standalone_phases[0].work.engine, "tma_store")

    def test_contract_plan_is_valid(self):
        from experiments.reproducers.profile_handwritten_dag_plan import build_nested_bundle
        from tilesight_for_tilelang.plan_validation import validate_analysis_plan

        bundle, _oracle = build_nested_bundle()
        report = validate_analysis_plan(bundle)
        self.assertTrue(report.valid, report.diagnostics)

    def test_invalid_pipeline_capacity_is_explicit(self):
        from experiments.reproducers.profile_handwritten_dag_plan import build_nested_bundle
        from tilesight_for_tilelang.plan_validation import validate_analysis_plan

        bundle, _oracle = build_nested_bundle()
        schedule = bundle.schedule
        loop = schedule.periodic_loops[0]
        lifetime = replace(loop.pipeline_buffers[0], capacity=3)
        invalid_loop = replace(loop, pipeline_buffers=(lifetime,))
        invalid_schedule = replace(schedule, periodic_loops=(invalid_loop,))
        report = validate_analysis_plan(replace(bundle, schedule=invalid_schedule))
        self.assertFalse(report.valid)
        self.assertIn(
            "INVALID_PIPELINE_CAPACITY",
            {item.code for item in report.diagnostics},
        )

    def test_timing_cannot_be_embedded_in_schedule_plan(self):
        from experiments.reproducers.profile_handwritten_dag_plan import build_nested_bundle
        from tilesight_for_tilelang.plan_validation import validate_analysis_plan

        bundle, _oracle = build_nested_bundle()
        schedule = bundle.schedule
        loop = schedule.periodic_loops[0]
        lifetime = replace(loop.pipeline_buffers[0], minimum_residence_s=1e-9)
        invalid_loop = replace(
            loop,
            pipeline_buffers=(lifetime,) + loop.pipeline_buffers[1:],
        )
        report = validate_analysis_plan(
            replace(
                bundle,
                schedule=replace(
                    schedule,
                    periodic_loops=(invalid_loop,) + schedule.periodic_loops[1:],
                ),
            )
        )
        self.assertFalse(report.valid)
        self.assertIn(
            "TIMING_LEAKED_INTO_PLAN",
            {item.code for item in report.diagnostics},
        )

    def test_dangling_semantic_edge_is_rejected(self):
        from experiments.reproducers.profile_primitive_graph_conformance import (
            build_conformance_bundle,
        )
        from tilesight_for_tilelang.models import DependencyEdge
        from tilesight_for_tilelang.plan_validation import validate_analysis_plan

        bundle = build_conformance_bundle()
        semantic = replace(
            bundle.semantic,
            dependencies=bundle.semantic.dependencies
            + (DependencyEdge("missing", "scale", "control"),),
        )
        report = validate_analysis_plan(replace(bundle, semantic=semantic))
        self.assertFalse(report.valid)
        self.assertIn(
            "DANGLING_SEMANTIC_EDGE",
            {item.code for item in report.diagnostics},
        )

    def test_model_estimate_cannot_be_fixed_resource_order(self):
        from experiments.reproducers.profile_primitive_graph_conformance import (
            build_conformance_bundle,
        )
        from tilesight_for_tilelang.models import (
            FactSource,
            PhaseOccurrencePlan,
            ResourceOrderPlan,
        )
        from tilesight_for_tilelang.plan_validation import validate_analysis_plan

        bundle = build_conformance_bundle()
        loop = bundle.schedule.periodic_loops[0]
        invalid_order = ResourceOrderPlan(
            "cuda_core",
            tuple(PhaseOccurrencePlan(item.id) for item in loop.phases[:2]),
            FactSource("model_estimate", "test_solver_guess"),
        )
        schedule = replace(
            bundle.schedule,
            periodic_loops=(
                replace(loop, fixed_resource_orders=(invalid_order,)),
            ),
        )
        report = validate_analysis_plan(replace(bundle, schedule=schedule))
        self.assertFalse(report.valid)
        self.assertIn(
            "FIXED_ORDER_WITHOUT_PROGRAM_EVIDENCE",
            {item.code for item in report.diagnostics},
        )

    def test_logical_and_physical_blocks_are_retained_as_distinct_facts(self):
        from experiments.reproducers.profile_primitive_graph_conformance import (
            build_conformance_bundle,
        )
        from tilesight_for_tilelang.models import FactSource, PhysicalLaunchFacts
        from tilesight_for_tilelang.plan_validation import validate_analysis_plan

        bundle = build_conformance_bundle()
        physical = PhysicalLaunchFacts(
            physical_grid=None,
            physical_block=(384, 1, 1),
            sources=(FactSource("generated_cuda", "test", "generated_cuda"),),
        )
        report = validate_analysis_plan(replace(bundle, physical=physical))
        self.assertTrue(report.valid, report.diagnostics)
        diagnostic = next(
            item
            for item in report.diagnostics
            if item.code == "LOGICAL_PHYSICAL_BLOCK_DIFFER"
        )
        self.assertEqual(
            diagnostic.details,
            {
                "logical_block": bundle.semantic.launch.block,
                "physical_block": (384, 1, 1),
            },
        )


if __name__ == "__main__":
    unittest.main()
