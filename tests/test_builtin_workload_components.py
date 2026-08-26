from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import sys
import unittest


REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))


def _gemm_bundle():
    from experiments.reproducers.profile_handwritten_gemm_plan_new_api import (
        build_semantic_gemm_plan,
    )
    from tilesight_for_tilelang.gemm_schedule import build_gemm_analysis_bundle
    from tilesight_for_tilelang.physical_binding import bind_schedule_phases_to_physical
    from tilesight_for_tilelang.physical_extractor import (
        PhysicalArchLimits,
        estimate_residency_from_physical_facts,
        extract_cuda_physical_facts,
    )

    source = (REPO_ROOT / "tests" / "fixtures" / "hopper_gemm_kernel.cu").read_text(
        encoding="utf-8"
    )
    physical = extract_cuda_physical_facts(
        source,
        physical_grid=(1, 132, 1),
        dynamic_smem_bytes=49152,
        static_smem_bytes=1024,
    )
    occupancy = estimate_residency_from_physical_facts(
        physical,
        PhysicalArchLimits(2048, 32, 65536, 227328),
    )
    bundle = build_gemm_analysis_bundle(
        build_semantic_gemm_plan(132),
        physical=physical,
        occupancy=occupancy,
    )
    return bind_schedule_phases_to_physical(bundle)


class BuiltinWorkloadComponentTest(unittest.TestCase):
    def test_physical_association_and_candidates_use_real_compiled_structure(self):
        from tilesight_for_tilelang.facts import AnalysisFactView
        from tilesight_for_tilelang.workload_models import (
            ResourceCapacityComponent,
            TmaPeriodicResourceBundleComponent,
            WgmmaDependencyChainComponent,
        )

        bundle = _gemm_bundle()
        self.assertEqual(len(bundle.phase_bindings), 3)
        self.assertTrue(all(item.confidence == "exact" for item in bundle.phase_bindings))
        self.assertTrue(
            all(item.evidence[0].kind == "semantic_tir" for item in bundle.phase_bindings)
        )
        view = AnalysisFactView(bundle)

        wgmma = WgmmaDependencyChainComponent()
        wgmma_candidates = wgmma.find_candidates(view)
        self.assertEqual(len(wgmma_candidates), 1)
        wgmma_candidate = wgmma_candidates[0]
        self.assertEqual(wgmma_candidate.attributes["instruction_shape"], (64, 128, 16))
        self.assertEqual(wgmma_candidate.attributes["instructions_per_iteration"], 4)
        self.assertEqual(wgmma_candidate.attributes["consumer_warpgroups_per_cta"], 1)
        self.assertEqual(wgmma_candidate.attributes["operand_mode"], "shared_shared")
        self.assertEqual(wgmma_candidate.attributes["dependency_pattern"], "accumulator_carried")

        tma = TmaPeriodicResourceBundleComponent()
        tma_candidates = tma.find_candidates(view)
        self.assertEqual(len(tma_candidates), 1)
        tma_candidate = tma_candidates[0]
        self.assertEqual(tma_candidate.attributes["request_bytes"], (8192, 8192))
        self.assertEqual(tma_candidate.attributes["requests_per_iteration"], 2)
        self.assertEqual(tma_candidate.attributes["pipeline_stages"], 3)
        self.assertEqual(tma_candidate.attributes["producer_threads"], 128)
        self.assertEqual(tma_candidate.attributes["consumer_shared_bytes_per_iteration"], 16384)

        capacity = ResourceCapacityComponent()
        capacity_candidates = capacity.find_candidates(view)
        self.assertEqual(len(capacity_candidates), 1)
        self.assertEqual(capacity_candidates[0].attributes["work_flops"], 1048576.0)

    def test_keys_do_not_depend_on_phase_or_kernel_names(self):
        from tilesight_for_tilelang.facts import AnalysisFactView
        from tilesight_for_tilelang.workload_models import (
            TmaPeriodicResourceBundleComponent,
            WgmmaDependencyChainComponent,
        )

        view = AnalysisFactView(_gemm_bundle())
        for component in (
            WgmmaDependencyChainComponent(),
            TmaPeriodicResourceBundleComponent(),
        ):
            candidate = component.find_candidates(view)[0]
            renamed = replace(
                candidate,
                candidate_id="renamed-candidate",
                facts_digest="f" * 64,
                phase_ids=tuple(f"renamed_{index}" for index, _ in enumerate(candidate.phase_ids)),
            )
            self.assertEqual(
                component.build_key(candidate).digest,
                component.build_key(renamed).digest,
            )

    def test_wgmma_key_is_family_agnostic_and_stable_when_softcap_is_inserted(self):
        from tilesight_for_tilelang.facts import AnalysisFactView
        from tilesight_for_tilelang.models import (
            ElementwiseOp,
            PhaseOccurrencePlan,
            RegionPlan,
            SchedulePhasePlan,
            WorkPlan,
        )
        from tilesight_for_tilelang.workload_models import WgmmaDependencyChainComponent

        bundle = _gemm_bundle()
        component = WgmmaDependencyChainComponent()
        original_key = component.build_key(
            component.find_candidates(AnalysisFactView(bundle))[0]
        )

        softcap_operation = ElementwiseOp(
            id="score_softcap",
            source_path="attention.py:softcap",
            loop_ids=("ko",),
            inputs=(RegionPlan("C_local", ((0, 128), (0, 128))),),
            output=RegionPlan("C_local", ((0, 128), (0, 128))),
            expression_ops=("divide", "tanh", "multiply"),
            element_count=128 * 128,
            sfu_ops_per_element=1.0,
        )
        softcap_phase = SchedulePhasePlan(
            "score_softcap",
            "consumer",
            WorkPlan("elementwise", flops=3 * 128 * 128, engine="sfu"),
            ("C_local",),
            ("C_local",),
            ("score_softcap",),
        )
        loop = bundle.schedule.periodic_loops[0]
        consumer = next(actor for actor in loop.actors if actor.id == "consumer")
        modified_consumer = replace(
            consumer,
            phase_ids=consumer.phase_ids + (softcap_phase.id,),
            sequence=consumer.sequence + (PhaseOccurrencePlan(softcap_phase.id),),
        )
        modified_loop = replace(
            loop,
            phases=loop.phases + (softcap_phase,),
            actors=tuple(
                modified_consumer if actor.id == consumer.id else actor
                for actor in loop.actors
            ),
        )
        attention_bundle = replace(
            bundle,
            semantic=replace(
                bundle.semantic,
                kernel_id="attention_with_softcap",
                operations=bundle.semantic.operations + (softcap_operation,),
            ),
            schedule=replace(bundle.schedule, periodic_loops=(modified_loop,)),
        )

        attention_candidates = component.find_candidates(
            AnalysisFactView(attention_bundle)
        )
        self.assertEqual(len(attention_candidates), 1)
        self.assertNotEqual(attention_candidates[0].facts_digest, bundle.facts_digest)
        self.assertEqual(component.build_key(attention_candidates[0]), original_key)

    def test_components_produce_distinct_auditable_evidence(self):
        from tilesight_for_tilelang.facts import AnalysisFactView
        from tilesight_for_tilelang.workload_models import (
            CalibrationObservation,
            ResourceCapacityComponent,
            TmaPeriodicResourceBundleComponent,
            WaveExecutionContext,
            WgmmaDependencyChainComponent,
        )

        view = AnalysisFactView(_gemm_bundle())
        wave = WaveExecutionContext("full", 0, 132, 132, 1, 132, 132)

        wgmma = WgmmaDependencyChainComponent()
        wgmma_proposal = wgmma.resolve(
            wgmma.find_candidates(view)[0],
            CalibrationObservation(
                "h200-wgmma-chain/v1",
                {"dependent_latency_s_per_iteration": 206.592e-9},
                "a" * 64,
            ),
            wave,
        )
        self.assertEqual(wgmma_proposal.evidence[0].timing_component, "completion_latency")

        tma = TmaPeriodicResourceBundleComponent()
        tma_proposal = tma.resolve(
            tma.find_candidates(view)[0],
            CalibrationObservation(
                "h200-tma-periodic-bundle/v1",
                {
                    "steady_service_s_per_iteration": 381.954e-9,
                    "phase_projection": (0.5, 0.5),
                },
                "b" * 64,
            ),
            wave,
        )
        self.assertEqual(len(tma_proposal.evidence), 2)
        self.assertAlmostEqual(
            sum(item.value_s for item in tma_proposal.evidence),
            381.954e-9,
        )
        self.assertTrue(all(item.resource == "tma" for item in tma_proposal.evidence))

        capacity = ResourceCapacityComponent()
        capacity_proposal = capacity.resolve(
            capacity.find_candidates(view)[0],
            CalibrationObservation(
                "h200-resource-capacity/v1",
                {"capacity_per_second": 744.329e12},
                "c" * 64,
            ),
            wave,
        )
        self.assertEqual(capacity_proposal.evidence[0].resource, "tensor")
        self.assertAlmostEqual(
            capacity_proposal.evidence[0].value_s,
            1048576.0 * 132 / 744.329e12,
        )
        self.assertEqual(capacity_proposal.evidence[0].attributes["active_ctas"], 132)

    def test_ambiguous_instruction_fingerprint_does_not_guess(self):
        from tilesight_for_tilelang.facts import AnalysisFactView
        from tilesight_for_tilelang.physical_binding import bind_schedule_phases_to_physical
        from tilesight_for_tilelang.workload_models import WgmmaDependencyChainComponent

        bundle = _gemm_bundle()
        physical = replace(
            bundle.physical,
            instruction_groups=bundle.physical.instruction_groups
            + bundle.physical.instruction_groups,
        )
        unbound = replace(bundle, physical=physical, phase_bindings=())
        ambiguous = bind_schedule_phases_to_physical(unbound)
        mma_binding = next(
            item for item in ambiguous.phase_bindings if item.phase_id == "mma"
        )
        self.assertEqual(mma_binding.confidence, "ambiguous")
        self.assertEqual(
            WgmmaDependencyChainComponent().find_candidates(AnalysisFactView(ambiguous)),
            (),
        )


if __name__ == "__main__":
    unittest.main()
