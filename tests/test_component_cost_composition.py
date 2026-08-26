from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import sys
import unittest


REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))


class ComponentCostCompositionTest(unittest.TestCase):
    @staticmethod
    def _oracle():
        from tests.test_builtin_workload_components import _gemm_bundle
        from tilesight_for_tilelang.calibration_registry import default_calibration_registry
        from tilesight_for_tilelang.workload_models import (
            CalibrationApplicability,
            CompatibilityConstraints,
            ContextualCompositeCostOracle,
            TargetCapabilities,
            default_workload_model_registry,
        )

        bundle = _gemm_bundle()
        calibrations = default_calibration_registry()
        pack = calibrations.resolve("h200-sm90a-1500mhz-v3")
        components = default_workload_model_registry(
            TargetCapabilities("cuda", "sm_90a", bundle.schema_version)
        )
        applicability = CalibrationApplicability(
            "cuda",
            "sm_90a",
            sm_clock_mhz=1500,
            clock_lock_state="locked",
            compatibility=CompatibilityConstraints(
                adapter_versions=("0.2.0",),
                tilelang_versions=("0.1.12",),
            ),
        )
        return bundle, ContextualCompositeCostOracle(
            bundle,
            components,
            calibrations,
            pack,
            applicability,
        )

    @staticmethod
    def _full_wave():
        from tilesight_for_tilelang.costs import PlanWaveContext

        return PlanWaveContext(
            "full",
            132,
            132,
            132,
            132,
            1,
            132,
            {"kind": "cta", "cluster_size": 1},
        )

    def test_gemm_evidence_composes_three_phase_costs(self):
        bundle, oracle = self._oracle()
        bound = oracle.bind_context(self._full_wave())
        phases = bundle.schedule.periodic_loops[0].phases
        costs = {phase.work.engine: [] for phase in phases}
        for phase in phases:
            costs[phase.work.engine].append(bound.resolve(phase))

        self.assertEqual(len(costs["tma"]), 2)
        for cost in costs["tma"]:
            self.assertEqual(cost.fidelity, "exact_workload")
            self.assertAlmostEqual(cost.latency_s, 381.95416222459133e-9 / 2)
            self.assertEqual(cost.resources[0].resource, "tma")

        tensor = costs["tensor"][0]
        self.assertEqual(tensor.fidelity, "mixed_evidence")
        self.assertAlmostEqual(tensor.latency_s, 206.59199538024168e-9)
        self.assertEqual(tensor.resources[0].resource, "tensor")
        self.assertAlmostEqual(
            tensor.resources[0].service_time_s,
            1048576.0 * 132 / 744329096654663.8,
        )
        self.assertEqual(len(bound.binding_plan.matches), 3)
        self.assertTrue(all(item.status == "exact" for item in bound.binding_plan.matches))
        self.assertEqual(len(bound.binding_plan.component_records), 3)
        self.assertEqual(bound.binding_plan.facts_digest, bundle.facts_digest)
        self.assertIs(oracle.latest_binding_plan, bound.binding_plan)

        coverage = bound.coverage(phases)
        self.assertEqual(coverage.exact_count, 2)
        self.assertEqual(coverage.mixed_evidence_count, 1)
        self.assertEqual(coverage.unresolved_count, 0)

    def test_full_wave_calibration_does_not_leak_to_tail(self):
        bundle, oracle = self._oracle()
        tail = replace(
            self._full_wave(),
            wave_kind="tail",
            active_physical_sms=7,
            active_logical_slots=7,
            work_units=7,
        )
        bound = oracle.bind_context(tail)
        phases = bundle.schedule.periodic_loops[0].phases
        self.assertTrue(all(bound.try_resolve(phase) is None for phase in phases))
        self.assertTrue(all(item.status == "missing" for item in bound.binding_plan.matches))
        self.assertTrue(
            all("wave kind differs" in item.reason or "active CTA count differs" in item.reason for item in bound.binding_plan.matches)
        )

    def test_equal_priority_conflict_is_not_averaged(self):
        from tilesight_for_tilelang.workload_models import CostComposer, CostEvidence

        bundle, _oracle = self._oracle()
        phase = bundle.schedule.periodic_loops[0].phases[0]
        common = {
            "component_schema": "test/v1",
            "target_phase_ids": (phase.id,),
            "timing_component": "completion_latency",
            "source_kind": "measured",
        }
        cost, record = CostComposer.compose_phase(
            phase,
            (
                CostEvidence("one", value_s=1e-9, **common),
                CostEvidence("two", value_s=2e-9, **common),
            ),
        )
        self.assertIsNone(cost)
        self.assertEqual(record.status, "conflict")
        self.assertEqual(record.diagnostics[0].code, "COST_EVIDENCE_CONFLICT")

    def test_tail_capacity_fallback_is_distinct_from_strict_missing(self):
        from tilesight_for_tilelang.costs import PhaseCost, ResourceCost

        bundle, strict = self._oracle()

        class CapacityFallback:
            def try_resolve(self, phase):
                return PhaseCost(
                    9e-9,
                    (ResourceCost(phase.work.engine or "cuda", 9e-9),),
                    "resource_capacity_bound",
                    "test capacity",
                )

        capacity = type(strict)(
            strict.bundle,
            strict.component_registry,
            strict.calibration_registry,
            strict.calibration_pack,
            strict.applicability,
            fallback_oracle=CapacityFallback(),
        )
        tail = replace(
            self._full_wave(),
            wave_kind="tail",
            active_physical_sms=7,
            active_logical_slots=7,
            work_units=7,
        )
        phases = bundle.schedule.periodic_loops[0].phases
        strict_bound = strict.bind_context(tail)
        capacity_bound = capacity.bind_context(tail)
        self.assertTrue(all(strict_bound.try_resolve(phase) is None for phase in phases))
        self.assertTrue(
            all(
                capacity_bound.resolve(phase).fidelity == "resource_capacity_bound"
                for phase in phases
            )
        )
        self.assertTrue(
            all(record.status == "fallback" for record in capacity_bound.composition_report.records[:3])
        )


if __name__ == "__main__":
    unittest.main()
