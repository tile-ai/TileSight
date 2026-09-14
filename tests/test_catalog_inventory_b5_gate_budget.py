from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from experiments.reproducers.capture_tilelang_surface_manifest import (
    _write_publication_rejection,
)
from tests.test_catalog_inventory_b3 import (
    _ADAPTER_REVISION,
    _TILELANG_REVISION,
    _component_observations,
    _locator_observation,
    _mini_catalog,
    _semantic_observation,
)
from tilesight_for_tilelang.catalog.inventory import (
    CaptureMode,
    InventoryContext,
    InventoryProfileContract,
    InventoryScannerCatalog,
    InventoryWorkflowPublicationError,
    RequiredScannerContract,
    ScanCompleteness,
    ScannerResult,
    ScannerRun,
    SourceRevision,
    WorktreeIdentity,
    replay_inventory_capture,
    run_inventory_workflow,
)
from tilesight_for_tilelang.catalog.inventory.types import ObservationKind


class _CountingScanner:
    scanner_id = "test.counting"
    scanner_version = "1.0"
    scope_id = "test.single_capture"
    observation_kinds = (
        ObservationKind.DECLARED_SYMBOL,
        ObservationKind.SEMANTIC_HANDLER,
        ObservationKind.UPSTREAM_SOURCE_LOCATOR,
    )

    def __init__(self, observations):
        self.observations = observations
        self.calls = 0

    def scan(self, _context):
        self.calls += 1
        return ScannerResult(
            ScannerRun(
                self.scanner_id,
                self.scanner_version,
                self.scope_id,
                ScanCompleteness.COMPLETE,
                tuple(sorted(item.subject_key for item in self.observations)),
                (),
            ),
            tuple(sorted(self.observations, key=lambda item: item.identity)),
        )


class GateBudgetTest(unittest.TestCase):
    def test_public_facade_does_not_import_internal_inventory(self):
        environment = dict(os.environ)
        source_root = str(REPO_ROOT / "src")
        existing = environment.get("PYTHONPATH")
        environment["PYTHONPATH"] = (
            source_root if not existing else source_root + os.pathsep + existing
        )
        code = (
            "import sys\n"
            "import tilesight_for_tilelang\n"
            "from tilesight_for_tilelang import profile_source_file\n"
            "assert callable(profile_source_file)\n"
            "assert not any(name.startswith("
            "'tilesight_for_tilelang.catalog.inventory') for name in sys.modules)\n"
        )
        result = subprocess.run(
            (sys.executable, "-c", code),
            cwd=REPO_ROOT,
            env=environment,
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_workflow_scans_once_and_all_downstream_replays_scan_zero_times(self):
        catalog, gemm, component = _mini_catalog()
        raw_observations = (
            _semantic_observation(),
            *_component_observations(component),
            *(_locator_observation(item) for item in gemm.authority_refs),
        )
        observations = tuple(
            replace(item, scanner_id="test.counting") for item in raw_observations
        )
        scanner = _CountingScanner(observations)
        builder = InventoryScannerCatalog()
        builder.register(scanner)
        registry = builder.freeze()
        identity = WorktreeIdentity(_ADAPTER_REVISION, None)
        head = identity.head_revision
        context = InventoryContext(
            REPO_ROOT,
            REPO_ROOT / "src" / "tilesight_for_tilelang",
            REPO_ROOT / "tests",
            catalog,
            head,
            "tilelang-v0.1.12-sm90a-v1",
            "sm_90a",
            adapter_repository="adapter",
        )
        profile = InventoryProfileContract(
            context.profile_id,
            context.target_architecture,
            "adapter",
            (
                RequiredScannerContract(
                    scanner.scanner_id,
                    scanner.scanner_version,
                    scanner.scope_id,
                    scanner.observation_kinds,
                ),
            ),
        )
        with patch(
            "tilesight_for_tilelang.catalog.inventory.workflow.git_worktree_identity",
            return_value=identity,
        ) as identity_probe:
            result = run_inventory_workflow(
                context,
                registry,
                profile=profile,
                capture_mode=CaptureMode.PREVIEW,
                source_revisions=(
                    SourceRevision("adapter", head),
                    SourceRevision("tile-ai/tilelang", _TILELANG_REVISION),
                ),
                captured_at_utc="2026-08-31T00:00:00Z",
                generated_at_utc="2026-08-31T00:00:00Z",
            )
        identity_probe.assert_called_once_with(REPO_ROOT)
        self.assertEqual(scanner.calls, 1)
        self.assertEqual(result.capture_scan_passes, 1)
        self.assertEqual(result.scanner_runs, 1)

        replayed = replay_inventory_capture(
            result.capture,
            catalog,
            profile=profile,
            target_architecture="sm_90a",
            generated_at_utc="2026-08-31T01:00:00Z",
        )
        self.assertEqual(scanner.calls, 1)
        self.assertEqual(replayed.capture_scan_passes, 0)
        self.assertEqual(
            replayed.manifest.manifest_digest, result.manifest.manifest_digest
        )
        self.assertEqual(replayed.generated_docs, result.generated_docs)

    def test_publication_rejection_preserves_the_single_scan_evidence(self):
        catalog, gemm, component = _mini_catalog()
        raw_observations = (
            *_component_observations(component),
            *(_locator_observation(item) for item in gemm.authority_refs),
        )
        observations = tuple(
            replace(item, scanner_id="test.counting") for item in raw_observations
        )
        scanner = _CountingScanner(observations)
        builder = InventoryScannerCatalog()
        builder.register(scanner)
        registry = builder.freeze()
        identity = WorktreeIdentity(_ADAPTER_REVISION, None)
        context = InventoryContext(
            REPO_ROOT,
            REPO_ROOT / "src" / "tilesight_for_tilelang",
            REPO_ROOT / "tests",
            catalog,
            identity.head_revision,
            "tilelang-v0.1.12-sm90a-v1",
            "sm_90a",
            adapter_repository="adapter",
        )
        profile = InventoryProfileContract.from_registry(
            context.profile_id,
            context.target_architecture,
            context.adapter_repository,
            registry,
        )
        with self.assertRaises(InventoryWorkflowPublicationError) as raised:
            run_inventory_workflow(
                context,
                registry,
                profile=profile,
                capture_mode=CaptureMode.PUBLISHED,
                source_revisions=(
                    SourceRevision("adapter", identity.head_revision),
                    SourceRevision("tile-ai/tilelang", _TILELANG_REVISION),
                ),
                captured_at_utc="2026-08-31T00:00:00Z",
                generated_at_utc="2026-08-31T00:00:00Z",
                worktree_identity=identity,
            )
        self.assertEqual(scanner.calls, 1)
        self.assertEqual(raised.exception.capture_scan_passes, 1)
        self.assertEqual(raised.exception.scanner_runs, 1)
        self.assertFalse(raised.exception.reconciliation.valid)
        self.assertEqual(
            raised.exception.capture.payload.scanner_runs[0].scanner_id,
            scanner.scanner_id,
        )
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            stale = output / "compatibility-manifest.json"
            stale.write_text('{"stale": true}\n', encoding="utf-8")
            _write_publication_rejection(
                output,
                raised.exception,
                wall_time_seconds=1.25,
            )
            self.assertFalse(stale.exists())
            self.assertEqual(
                {item.name for item in output.iterdir()},
                {
                    "gate-summary.json",
                    "inventory-capture.json",
                    "reconciliation-report.json",
                },
            )
            summary = json.loads(
                (output / "gate-summary.json").read_text(encoding="utf-8")
            )
            self.assertIsNone(summary["manifest_digest"])
            self.assertEqual(summary["capture_scan_passes"], 1)
            self.assertEqual(summary["scanner_runs"], 1)
            self.assertEqual(summary["publication_error"], str(raised.exception))

        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            (output / "compatibility-manifest.json").mkdir()
            with self.assertRaisesRegex(
                RuntimeError, "cannot clear stale compatibility manifest"
            ):
                _write_publication_rejection(
                    output,
                    raised.exception,
                    wall_time_seconds=1.25,
                )


if __name__ == "__main__":
    unittest.main()
