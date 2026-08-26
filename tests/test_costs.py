from __future__ import annotations

from pathlib import Path
import sys
import unittest


REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))


class CostCoverageTest(unittest.TestCase):
    @staticmethod
    def _complete_profile():
        from tilesight_for_tilelang.calibration import (
            CalibrationProvenance,
            ResourceCapacity,
            ResourceCapacityProfile,
        )

        provenance = CalibrationProvenance("test", "unit-test")
        return ResourceCapacityProfile(
            "test",
            4,
            tuple(
                ResourceCapacity(name, capacity, unit, provenance)
                for name, capacity, unit in (
                    ("tensor.fp16", 100.0e12, "flop"),
                    ("cuda.fp32", 40.0e12, "flop"),
                    ("sfu", 4.0e12, "op"),
                    ("memory.ddr", 4.0e12, "byte"),
                    ("memory.l2", 10.0e12, "byte"),
                    ("memory.smem", 20.0e12, "byte"),
                )
            ),
        )

    def test_capacity_fallback_is_explicit_and_refuses_reduction_and_store(self):
        from experiments.reproducers.profile_primitive_graph_conformance import (
            build_conformance_bundle,
        )
        from tilesight_for_tilelang.calibration import (
            CalibrationProvenance,
            ResourceCapacity,
            ResourceCapacityProfile,
        )
        from tilesight_for_tilelang.costs import (
            CapacityPlanCostOracle,
            CompositePlanCostOracle,
        )

        provenance = CalibrationProvenance("test", "unit-test")
        profile = ResourceCapacityProfile(
            "test",
            4,
            (
                ResourceCapacity("cuda.fp32", 40.0e12, "flop", provenance),
                ResourceCapacity("sfu", 4.0e12, "op", provenance),
            ),
        )
        bundle = build_conformance_bundle()
        phases = (
            tuple(bundle.schedule.periodic_loops[0].phases)
            + tuple(bundle.schedule.standalone_phases)
        )
        oracle = CompositePlanCostOracle((CapacityPlanCostOracle(profile),))
        report = oracle.coverage(phases)
        self.assertEqual(report.exact_count, 0)
        self.assertEqual(report.capacity_bound_count, 3)
        self.assertEqual(report.unresolved_count, 2)
        statuses = {item.phase_id: item.status for item in report.entries}
        self.assertEqual(statuses["scale"], "resource_capacity_bound")
        self.assertEqual(statuses["softcap"], "resource_capacity_bound")
        self.assertEqual(statuses["row_max"], "unresolved")
        self.assertEqual(statuses["store"], "unresolved")

    def test_exact_calibration_matches_work_and_wave_not_phase_id(self):
        from dataclasses import replace

        from experiments.reproducers.profile_primitive_graph_conformance import (
            build_conformance_bundle,
        )
        from tilesight_for_tilelang.costs import (
            ExactPrimitiveCalibration,
            ExactPrimitiveCostOracle,
            PhaseCost,
            PlanWaveContext,
            PrimitiveCalibrationKey,
            PrimitiveExecutionSignature,
            PrimitiveWorkSignature,
            ResourceCost,
        )

        phase = build_conformance_bundle().schedule.periodic_loops[0].phases[0]
        execution = PrimitiveExecutionSignature("h200", 2, 256, 128, 128)
        full_wave = PlanWaveContext(
            "full",
            132,
            132,
            132,
            132,
            1,
            132,
            {"kind": "cta"},
        )
        measured = PhaseCost(
            19e-9,
            (ResourceCost("cuda", 11e-9),),
            fidelity="exact_workload",
            source="locked H200 CUPTI primitive sweep",
        )
        record = ExactPrimitiveCalibration(
            PrimitiveCalibrationKey(
                PrimitiveWorkSignature.from_phase(phase),
                execution,
                "full",
                132,
                1,
            ),
            measured,
        )
        oracle = ExactPrimitiveCostOracle((record,), execution)
        self.assertEqual(
            oracle.bind_context(full_wave).resolve(replace(phase, id="equivalent")),
            measured,
        )
        tail_wave = replace(
            full_wave,
            wave_kind="tail",
            active_physical_sms=7,
            active_logical_slots=7,
            work_units=7,
        )
        self.assertIsNone(
            oracle.bind_context(tail_wave).try_resolve(phase),
            "a full-wave observation must not be reused for a tail wave",
        )

    def test_model_feasible_bound_resolves_complete_conformance_graph(self):
        from experiments.reproducers.profile_primitive_graph_conformance import (
            build_conformance_bundle,
        )
        from tilesight_for_tilelang.costs import ModelFeasibleBoundPlanCostOracle

        bundle = build_conformance_bundle()
        phases = (
            tuple(bundle.schedule.periodic_loops[0].phases)
            + tuple(bundle.schedule.standalone_phases)
        )
        oracle = ModelFeasibleBoundPlanCostOracle(
            self._complete_profile(),
            fallback_utilization=1.0,
        )
        costs = tuple(oracle.resolve(phase) for phase in phases)
        self.assertEqual(len(costs), len(phases))
        self.assertTrue(all(cost.fidelity == "resource_capacity_bound" for cost in costs))
        self.assertTrue(all(cost.latency_s > 0.0 for cost in costs))


if __name__ == "__main__":
    unittest.main()
