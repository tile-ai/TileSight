from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import unittest


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TILESIGHT_ROOTS = (
    REPO_ROOT.parent / "TileSight",
    REPO_ROOT.parent / "TileSight_author",
)


def _tilesight_root() -> Path:
    configured = os.environ.get("TILESIGHT_SOURCE_ROOT")
    if configured:
        return Path(configured)
    return next(
        (
            root
            for root in DEFAULT_TILESIGHT_ROOTS
            if (root / "tilesight" / "tilesight_new_api").is_dir()
        ),
        DEFAULT_TILESIGHT_ROOTS[0],
    )


def _tilesight_python(root: Path) -> Path | None:
    configured = os.environ.get("TILESIGHT_PYTHON")
    if configured:
        return Path(configured)
    candidates = (
        root / ".venv" / "Scripts" / "python.exe",
        root / ".venv" / "bin" / "python",
    )
    return next((item for item in candidates if item.is_file()), None)


class NewApiDagContractTest(unittest.TestCase):
    def _run(self, relative_script: str, *arguments: str) -> dict:
        root = _tilesight_root()
        python = _tilesight_python(root)
        if not (root / "tilesight" / "tilesight_new_api").is_dir() or python is None:
            self.skipTest(
                "set TILESIGHT_SOURCE_ROOT/TILESIGHT_PYTHON to run new-API contract"
            )
        command = [
            str(python),
            str(REPO_ROOT / relative_script),
            "--tilesight-python-path",
            str(root),
            *arguments,
        ]
        completed = subprocess.run(
            command,
            check=True,
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
        )
        return json.loads(completed.stdout)

    def test_official_generic_and_multi_order_contracts(self):
        report = self._run("experiments/reproducers/run_tilesight_new_api_dag_contract.py")
        native = report["native_nested"]
        self.assertEqual(native["grid"]["waves"], 2)
        self.assertAlmostEqual(native["kernel_body_us"], 3.072, places=5)
        multi = report["multi_order"]
        self.assertAlmostEqual(multi["lower_bounds"]["resource_ii"], 4.0)
        self.assertAlmostEqual(multi["best"]["ii"], 4.0)
        self.assertAlmostEqual(multi["worst"]["ii"], 7.0)
        self.assertAlmostEqual(multi["fixed_order_replay"]["best_ii"], 4.0)
        self.assertAlmostEqual(multi["fixed_order_replay"]["worst_ii"], 7.0)
        self.assertTrue(multi["search"]["complete"])

    def test_handwritten_analysis_plan_round_trip(self):
        report = self._run("experiments/reproducers/profile_handwritten_dag_plan.py")
        nested = report["nested"]
        self.assertEqual(nested["validation"], "complete")
        self.assertAlmostEqual(nested["selected_ii_ns"], 8.0, places=5)
        self.assertEqual(nested["waves"], 2)
        self.assertAlmostEqual(nested["kernel_body_us"], 3.072, places=5)
        multi = report["multi_order"]
        self.assertEqual(multi["validation"], "complete")
        self.assertAlmostEqual(multi["resource_ii"], 4.0)
        self.assertAlmostEqual(multi["best_ii"], 4.0)
        self.assertAlmostEqual(multi["worst_ii"], 7.0)
        self.assertAlmostEqual(multi["best_fixed_replay_ii"], 4.0)
        self.assertAlmostEqual(multi["worst_fixed_replay_ii"], 7.0)
        self.assertTrue(multi["search_complete"])

    def test_generic_elementwise_reduction_graph_is_scheduled(self):
        report = self._run("experiments/reproducers/profile_primitive_graph_conformance.py")
        self.assertEqual(report["graph_builder"], "generic_primitive_graph_v0")
        self.assertEqual(
            report["phase_ids"],
            ["scale", "softcap", "row_max", "normalize"],
        )
        self.assertEqual(report["states"], ["state_running_max"])
        self.assertEqual(report["carries"][0]["distance"], 1)
        self.assertEqual(report["resource_names"], ["cuda", "sfu"])
        self.assertGreater(report["selected_ii_ns"], 0.0)

    def test_handwritten_gemm_plan_new_api(self):
        report = self._run(
            "experiments/reproducers/profile_handwritten_gemm_plan_new_api.py"
        )
        self.assertTrue(report["analysis_plan_valid"])
        self.assertEqual(report["semantic_threads"], 128)
        self.assertEqual(report["physical_threads"], 256)
        self.assertEqual(report["resident_ctas_per_sm"], 1)
        self.assertEqual(report["residency_source"], "explicit_option")
        self.assertGreater(report["resource_ii_ns"], 0.0)
        self.assertGreater(report["kernel_body_us"], 0.0)

    def test_handwritten_gemm_tail_context_is_bound(self):
        report = self._run(
            "experiments/reproducers/profile_handwritten_gemm_plan_new_api.py",
            "--grid-ctas",
            "115",
        )
        self.assertEqual(report["waves"], 2)
        self.assertEqual(report["tail_work_units"], 1)
        self.assertEqual(report["tail_context_binding"], "bound")

    def test_public_outcome_reports_envelope_without_midpoint(self):
        report = self._run(
            "experiments/reproducers/run_public_adapter_outcome_contract.py"
        )
        outcome = report["outcome"]
        self.assertEqual(outcome["status"], "complete")
        self.assertFalse(outcome["physical_attainability_validated"])
        self.assertIsNotNone(outcome["coverage"]["cost"])
        self.assertEqual(outcome["coverage"]["cost"]["unresolved_count"], 0)
        policies = {item["order_policy"] for item in outcome["estimates"]}
        self.assertEqual(policies, {"model_best", "model_worst"})
        self.assertNotIn("midpoint", policies)
        for envelope in outcome["order_envelopes"]:
            self.assertLessEqual(
                envelope["optimistic"]["ii_s"],
                envelope["pessimistic"]["ii_s"],
            )
        missing = report["missing_cost_outcome"]
        self.assertEqual(missing["status"], "incomplete")
        self.assertIn(
            "MODELING_INCOMPLETE",
            {item["code"] for item in missing["diagnostics"]},
        )
        self.assertTrue(report["phase_to_semantic"])


if __name__ == "__main__":
    unittest.main()
