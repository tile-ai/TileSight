from __future__ import annotations

import copy
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from experiments.reproducers.check_dag_plan_anchor_manifest import (
    _git_tracked_changes,
    _git_untracked_changes,
    _validate_expectation_contract,
)
from tilesight_for_tilelang.dag_lowering_contract import (
    validate_adapter_contract_payload,
)

ANCHOR_MANIFEST = REPO_ROOT / "docs/manifests/dag-lowering-anchor-manifest-v1.json"
CONTRACT_MANIFEST = REPO_ROOT / "docs/manifests/dag-lowering-contract-v1.json"
REGRESSION_COMPARISON = (
    REPO_ROOT / "artifacts/dag-lowering-stage0-regression-comparison-h200.json"
)
DEFAULT_TILESIGHT_ROOT = REPO_ROOT.parent / "TileSight_author"


class DagLoweringStage0ContractTest(unittest.TestCase):
    def _manifests(self):
        manifest = json.loads(ANCHOR_MANIFEST.read_text(encoding="utf-8"))
        contract = json.loads(CONTRACT_MANIFEST.read_text(encoding="utf-8"))
        return manifest, contract

    def _expectation_errors(self, manifest):
        _baseline, contract = self._manifests()
        errors: list[str] = []
        _validate_expectation_contract(
            manifest, contract["adapter_contract"], errors
        )
        return errors

    def test_anchor_expectations_are_internally_consistent(self):
        manifest, _contract = self._manifests()
        errors = self._expectation_errors(manifest)
        self.assertEqual(errors, [])
        expected = manifest["capture"]["expected_request_ids_by_case"]
        observed = {
            case["case_id"]: [
                request["request_id"]
                for request in case["tilesight_readiness_expected"]["requests"]
            ]
            for case in manifest["cases"]
        }
        self.assertEqual(observed, expected)

    def test_ready_request_cannot_lose_static_assembly(self):
        manifest, _contract = self._manifests()
        mutated = copy.deepcopy(manifest)
        mutated["cases"][0]["tilesight_readiness_expected"]["requests"][0][
            "static_assembly"
        ] = "not_run"
        errors = self._expectation_errors(mutated)
        self.assertTrue(any("static_assembly=passed" in item for item in errors))

    def test_fft_not_ready_has_no_numeric_expectation(self):
        manifest, _contract = self._manifests()
        fft = manifest["cases"][-1]
        self.assertEqual(fft["model_request"], "not_requested")
        self.assertNotIn("periodic_lowering_expected", fft)
        self.assertNotIn("full_native_lowering_expected", fft)

    def test_periodic_selector_drift_is_rejected(self):
        manifest, _contract = self._manifests()
        mutated = copy.deepcopy(manifest)
        mutated["cases"][0]["tilesight_readiness_expected"]["requests"][0][
            "region_ids"
        ] = ["wrong.region"]
        errors = self._expectation_errors(mutated)
        self.assertTrue(any("periodic selectors differ" in item for item in errors))

    def test_full_native_root_drift_is_rejected(self):
        manifest, _contract = self._manifests()
        mutated = copy.deepcopy(manifest)
        mutated["cases"][0]["tilesight_readiness_expected"]["requests"][1][
            "root_region_id"
        ] = "wrong.root"
        errors = self._expectation_errors(mutated)
        self.assertTrue(any("full-native roots differ" in item for item in errors))

    def test_numeric_reference_and_context_are_required(self):
        manifest, _contract = self._manifests()
        mutated = copy.deepcopy(manifest)
        periodic = mutated["cases"][0]["periodic_lowering_expected"]
        del periodic["expected_selected_ii_s"]
        periodic["cost_contexts"][0]["estimate_scope"] = "official_wave"
        errors = self._expectation_errors(mutated)
        self.assertTrue(any("expected_selected_ii_s" in item for item in errors))
        self.assertTrue(any("estimate_scope differs" in item for item in errors))

    def test_non_finite_numeric_contract_is_rejected(self):
        manifest, _contract = self._manifests()
        for field in (
            "expected_total_s",
            "relative_tolerance",
            "absolute_tolerance_s",
        ):
            with self.subTest(field=field):
                mutated = copy.deepcopy(manifest)
                mutated["cases"][0]["full_native_lowering_expected"][field] = float(
                    "nan"
                )
                errors = self._expectation_errors(mutated)
                self.assertTrue(any(field in item for item in errors), errors)

    def test_attention_region_source_drift_is_rejected(self):
        manifest, _contract = self._manifests()
        mutated = copy.deepcopy(manifest)
        mutated["cases"][1]["tilesight_readiness_expected"]["requests"][0][
            "region_ids_source"
        ] = "periodic_selection.missing"
        errors = self._expectation_errors(mutated)
        self.assertTrue(any("unresolved region_ids_source" in item for item in errors))

    def test_every_adapter_contract_field_is_executable(self):
        _manifest, contract = self._manifests()
        baseline = contract["adapter_contract"]
        self.assertEqual(validate_adapter_contract_payload(baseline), ())
        for field in baseline:
            with self.subTest(field=field):
                mutated = copy.deepcopy(baseline)
                mutated[field] = "mutated"
                self.assertTrue(validate_adapter_contract_payload(mutated))

    def test_tracked_dirty_checkout_is_detected(self):
        with tempfile.TemporaryDirectory(dir=REPO_ROOT) as directory:
            root = Path(directory)
            subprocess.run(["git", "init", "-q", str(root)], check=True)
            subprocess.run(
                ["git", "-C", str(root), "config", "user.email", "stage0@test"],
                check=True,
            )
            subprocess.run(
                ["git", "-C", str(root), "config", "user.name", "Stage Zero"],
                check=True,
            )
            tracked = root / "tracked.txt"
            tracked.write_text("clean\n", encoding="utf-8")
            subprocess.run(["git", "-C", str(root), "add", "tracked.txt"], check=True)
            subprocess.run(
                ["git", "-C", str(root), "commit", "-q", "-m", "baseline"],
                check=True,
            )
            self.assertEqual(_git_tracked_changes(root), ())
            tracked.write_text("dirty\n", encoding="utf-8")
            self.assertTrue(_git_tracked_changes(root))

    def test_untracked_importable_source_is_detected(self):
        with tempfile.TemporaryDirectory(dir=REPO_ROOT) as directory:
            root = Path(directory)
            subprocess.run(["git", "init", "-q", str(root)], check=True)
            source = root / "src" / "package"
            source.mkdir(parents=True)
            (source / "runtime.py").write_text("VALUE = 1\n", encoding="utf-8")
            self.assertEqual(
                _git_untracked_changes(root, ("src",)),
                ("?? src/package/runtime.py",),
            )

    def test_h200_regression_comparison_has_equal_failure_sets(self):
        comparison = json.loads(REGRESSION_COMPARISON.read_text(encoding="utf-8"))
        base = set(comparison["base_failure_node_ids"])
        candidate = set(comparison["candidate_failure_node_ids"])
        self.assertEqual(candidate, base)
        self.assertTrue(comparison["comparison"]["failure_sets_equal"])
        self.assertEqual(comparison["comparison"]["new_failures"], [])
        self.assertEqual(comparison["comparison"]["resolved_failures"], [])

    def test_pinned_official_tilesight_contract(self):
        tilesight_root = Path(
            os.environ.get("TILESIGHT_SOURCE_ROOT", DEFAULT_TILESIGHT_ROOT)
        )
        python = Path(
            os.environ.get(
                "TILESIGHT_PYTHON",
                tilesight_root / ".venv" / "Scripts" / "python.exe",
            )
        )
        if not python.is_file():
            self.skipTest("set TILESIGHT_PYTHON to run the official contract gate")
        completed = subprocess.run(
            [
                str(python),
                str(
                    REPO_ROOT
                    / "experiments/reproducers/check_dag_lowering_contract.py"
                ),
                "--contract",
                str(CONTRACT_MANIFEST),
                "--adapter-root",
                str(REPO_ROOT),
                "--tilesight-root",
                str(tilesight_root),
            ],
            check=False,
            capture_output=True,
            text=True,
        )
        report = json.loads(completed.stdout)
        self.assertEqual(report["errors"], [], completed.stderr)
        self.assertEqual(report["status"], "pass")
        self.assertEqual(completed.returncode, 0)


if __name__ == "__main__":
    unittest.main()
