from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import sys
import unittest


REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))


class AnalysisFactViewTest(unittest.TestCase):
    def _bundle(self):
        from experiments.reproducers.profile_primitive_graph_conformance import (
            build_conformance_bundle,
        )

        return build_conformance_bundle()

    def test_independent_reconstruction_has_identical_facts_digest(self):
        from tilesight_for_tilelang.serialization import to_jsonable

        first = self._bundle()
        second = self._bundle()

        self.assertIsNot(first, second)
        self.assertEqual(first.facts_digest, second.facts_digest)
        self.assertEqual(to_jsonable(first), to_jsonable(second))

    def test_digest_covers_facts_but_not_diagnostic_wording(self):
        from tilesight_for_tilelang.models import Diagnostic

        bundle = self._bundle()
        with_diagnostic = replace(
            bundle,
            diagnostics=(Diagnostic("TEST", "warning", "wording only"),),
        )
        self.assertEqual(bundle.facts_digest, with_diagnostic.facts_digest)

        schedule = replace(bundle.schedule, scheduler="different_scheduler_fact")
        changed_fact = replace(bundle, schedule=schedule)
        self.assertNotEqual(bundle.facts_digest, changed_fact.facts_digest)

    def test_public_queries_do_not_expose_parser_private_state(self):
        from tilesight_for_tilelang.facts import AnalysisFactView

        bundle = self._bundle()
        view = AnalysisFactView(bundle)
        self.assertEqual(view.schema_version, bundle.schema_version)
        self.assertEqual(view.facts_digest, view.bundle.facts_digest)
        self.assertEqual(
            tuple(item.id for item in view.phases(region="kv_graph")),
            ("scale", "softcap", "row_max", "normalize"),
        )
        self.assertEqual(
            tuple(item.id for item in view.phases(region="kv_graph", resource="sfu")),
            ("softcap", "normalize"),
        )
        self.assertEqual(
            tuple(item.id for item in view.operations(phase="softcap")),
            ("softcap",),
        )
        self.assertEqual(
            tuple(item.phase_id for item in view.resource_sequence(
                actor="consumer", region="kv_graph", resource="sfu"
            )),
            ("softcap", "normalize"),
        )
        self.assertEqual(view.actor_for_phase("scale").id, "consumer")
        self.assertEqual(view.periodic_region("scale").id, "kv_graph")
        self.assertEqual(
            len(view.dependencies(src="softcap", layer="schedule")),
            2,
        )
        self.assertFalse(hasattr(view, "_internal_buffer_map"))

    def test_physical_binding_is_serializable_and_part_of_digest(self):
        from tilesight_for_tilelang.facts import AnalysisFactView
        from tilesight_for_tilelang.models import (
            ActorDomainPlan,
            PhasePhysicalBinding,
            SourceReferencePlan,
        )
        from tilesight_for_tilelang.serialization import to_jsonable

        bundle = self._bundle()
        binding = PhasePhysicalBinding(
            phase_id="softcap",
            physical_op_ids=("cuda:sfu:tanh:0",),
            actor_domain=ActorDomainPlan(
                "warpgroup",
                2,
                roles=("consumer_0", "consumer_1"),
                partition_kind="dual_consumer",
            ),
            evidence=(
                SourceReferencePlan(
                    "generated_cuda",
                    artifact_digest="a" * 64,
                    symbol="kernel",
                    source_path="generated.cu",
                    line_start=120,
                    line_end=145,
                ),
            ),
        )
        enriched = replace(bundle, phase_bindings=(binding,))
        view = AnalysisFactView(enriched)
        self.assertNotEqual(bundle.facts_digest, enriched.facts_digest)
        self.assertEqual(view.physical_bindings(phase="softcap"), (binding,))
        encoded = to_jsonable(enriched)
        self.assertEqual(encoded["phase_bindings"][0]["actor_domain"]["actor_count"], 2)
        self.assertEqual(encoded["facts_digest"], enriched.facts_digest)

    def test_unknown_binding_and_invalid_actor_domain_are_rejected(self):
        from tilesight_for_tilelang.facts import AnalysisFactView
        from tilesight_for_tilelang.models import (
            ActorDomainPlan,
            PhasePhysicalBinding,
        )

        with self.assertRaises(ValueError):
            ActorDomainPlan("warpgroup", 2, roles=("only_one",))

        bundle = self._bundle()
        invalid = PhasePhysicalBinding(
            "missing_phase",
            (),
            ActorDomainPlan("unknown", 1),
            (),
            confidence="ambiguous",
        )
        with self.assertRaisesRegex(ValueError, "unknown phase"):
            AnalysisFactView(replace(bundle, phase_bindings=(invalid,)))

    def test_validation_rejects_unsourced_exact_binding(self):
        from tilesight_for_tilelang.models import (
            ActorDomainPlan,
            PhasePhysicalBinding,
        )
        from tilesight_for_tilelang.plan_validation import validate_analysis_plan

        bundle = self._bundle()
        invalid_binding = PhasePhysicalBinding(
            "softcap",
            (),
            ActorDomainPlan("warpgroup", 1),
            (),
        )
        report = validate_analysis_plan(
            replace(bundle, phase_bindings=(invalid_binding,))
        )
        self.assertFalse(report.valid)
        self.assertEqual(
            {
                item.code
                for item in report.diagnostics
                if item.severity == "error"
            },
            {"EMPTY_EXACT_PHYSICAL_BINDING", "UNSOURCED_EXACT_PHYSICAL_BINDING"},
        )


if __name__ == "__main__":
    unittest.main()
