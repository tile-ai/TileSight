from __future__ import annotations

import copy
import dataclasses
import os
import subprocess
import sys
import unittest
from dataclasses import replace
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from tilesight_for_tilelang.catalog.fields import STAGE_A_FIELDS
from tilesight_for_tilelang.catalog.inventory import (
    COMPATIBILITY_MANIFEST_SCHEMA_VERSION,
    INVENTORY_SCHEMA_VERSION,
    CaptureMode,
    CompatibilityManifestEnvelope,
    CompatibilityManifestPayload,
    ConditionEvaluationError,
    ConditionResult,
    DisplayLocation,
    FieldEvidence,
    InventoryCaptureEnvelope,
    InventoryCapturePayload,
    InventoryCodecError,
    InventoryIssue,
    InventoryObservation,
    IssueSeverity,
    ObservationKind,
    ReconciliationReport,
    ReconciliationStatus,
    ReconciliationSummary,
    RelationEvaluation,
    ScanCompleteness,
    ScannerRun,
    SourceEvidence,
    SourceRevision,
    SurfaceCompatibilityProof,
    compatibility_manifest_to_payload,
    create_compatibility_manifest_envelope,
    create_inventory_capture_envelope,
    decode_compatibility_manifest,
    decode_inventory_capture,
    decode_reconciliation_report,
    evaluate_condition,
    inventory_capture_to_payload,
    reconciliation_report_to_payload,
)
from tilesight_for_tilelang.catalog.types import (
    AllOf,
    Always,
    AnyOf,
    EvidenceStage,
    Not,
    PredicateOperator,
    RelationPredicate,
)

_SHA_A = "sha256:" + "a" * 64
_SHA_B = "sha256:" + "b" * 64
_SHA_C = "sha256:" + "c" * 64
_ADAPTER_REVISION = "1" * 40
_TILELANG_REVISION = "2" * 40


def _evidence() -> SourceEvidence:
    return SourceEvidence(
        "adapter",
        _ADAPTER_REVISION,
        "src/tilesight_for_tilelang/semantic_handler_registry.py",
        "_HANDLERS",
        _SHA_A,
    )


def _observation() -> InventoryObservation:
    return InventoryObservation(
        ObservationKind.SEMANTIC_HANDLER,
        "semantic_handler:tl.tileop.gemm",
        (
            ("call_identity", "tl.tileop.gemm"),
            ("fact_kinds", ("semantic.operation.contraction",)),
        ),
        (_evidence(),),
        "builtin.semantic_handlers",
        "1.0",
    )


def _capture_payload(
    *,
    mode: CaptureMode = CaptureMode.PUBLISHED,
    diff_digest: str | None = None,
) -> InventoryCapturePayload:
    observation = _observation()
    return InventoryCapturePayload(
        INVENTORY_SCHEMA_VERSION,
        mode,
        _ADAPTER_REVISION,
        diff_digest,
        "1.0",
        _SHA_B,
        "tilelang-v0.1.12-sm90a-v1",
        (
            SourceRevision("adapter", _ADAPTER_REVISION),
            SourceRevision("tilelang", _TILELANG_REVISION),
        ),
        (
            ScannerRun(
                "builtin.semantic_handlers",
                "1.0",
                "adapter.semantic_handlers",
                ScanCompleteness.COMPLETE,
                (observation.subject_key,),
                (),
            ),
        ),
        (observation,),
    )


def _manifest_payload(
    *,
    mode: CaptureMode = CaptureMode.PUBLISHED,
    diff_digest: str | None = None,
) -> CompatibilityManifestPayload:
    return CompatibilityManifestPayload(
        COMPATIBILITY_MANIFEST_SCHEMA_VERSION,
        mode,
        "tilelang-v0.1.12-sm90a-v1",
        _ADAPTER_REVISION,
        diff_digest,
        "1.0",
        _SHA_B,
        _SHA_C,
        "sm_90a",
        (
            SourceRevision("adapter", _ADAPTER_REVISION),
            SourceRevision("tilelang", _TILELANG_REVISION),
        ),
        (
            SurfaceCompatibilityProof(
                "TL.SEM.GEMM.V1",
                ("semantic_handler:tl.tileop.gemm",),
                (_SHA_A,),
                ReconciliationStatus.MATCHED,
            ),
        ),
        (
            RelationEvaluation(
                "REL.TL.GEMM.WGMMA.HOPPER.V1",
                ConditionResult.PROVED,
                ("FIELD.ANALYSIS.TARGET_ARCH.V1",),
            ),
        ),
        ReconciliationSummary(1, 0, 0, 0),
    )


class InventoryContractTest(unittest.TestCase):
    def test_all_contract_dataclasses_are_frozen(self):
        contract_types = (
            SourceRevision,
            SourceEvidence,
            InventoryObservation,
            ScannerRun,
            DisplayLocation,
            InventoryCapturePayload,
            InventoryCaptureEnvelope,
            InventoryIssue,
            ReconciliationReport,
            FieldEvidence,
            SurfaceCompatibilityProof,
            RelationEvaluation,
            ReconciliationSummary,
            CompatibilityManifestPayload,
            CompatibilityManifestEnvelope,
        )
        for contract_type in contract_types:
            with self.subTest(contract_type=contract_type.__name__):
                self.assertTrue(dataclasses.is_dataclass(contract_type))
                self.assertTrue(contract_type.__dataclass_params__.frozen)

    def test_contracts_are_frozen_and_normalized(self):
        observation = _observation()
        with self.assertRaises(dataclasses.FrozenInstanceError):
            observation.subject_key = "forged"
        with self.assertRaises(TypeError):
            replace(observation, kind=ObservationKind.SEMANTIC_HANDLER.value)
        with self.assertRaisesRegex(TypeError, "homogeneous tuple"):
            replace(observation, normalized_payload=(("cost", 1.5),))
        with self.assertRaisesRegex(TypeError, "homogeneous tuple"):
            replace(observation, normalized_payload=(("path", Path("source.py")),))
        with self.assertRaisesRegex(TypeError, "homogeneous tuple"):
            replace(observation, normalized_payload=(("set", {"value"}),))
        with self.assertRaisesRegex(TypeError, "one exact type"):
            replace(observation, normalized_payload=(("mixed", (1, True)),))
        with self.assertRaisesRegex(ValueError, "sorted and unique"):
            replace(
                observation,
                normalized_payload=(("z", "last"), ("a", "first")),
            )
        with self.assertRaisesRegex(ValueError, "POSIX"):
            replace(_evidence(), path="src\\module.py")
        with self.assertRaisesRegex(ValueError, "repository-relative"):
            replace(_evidence(), path="C:/src/module.py")
        with self.assertRaisesRegex(ValueError, "normalized repository path"):
            replace(_evidence(), path="src/../module.py")
        with self.assertRaisesRegex(ValueError, "sorted and unique"):
            ScannerRun(
                "scanner",
                "1.0",
                "scope",
                ScanCompleteness.COMPLETE,
                ("z", "a"),
                (),
            )
        with self.assertRaisesRegex(ValueError, "active schema version"):
            replace(_capture_payload(), inventory_schema_version="1.1")
        with self.assertRaisesRegex(ValueError, "repository once"):
            replace(
                _capture_payload(),
                source_revisions=(
                    SourceRevision("adapter", _ADAPTER_REVISION),
                    SourceRevision("adapter", _TILELANG_REVISION),
                ),
            )

    def test_capture_roundtrip_is_strict_and_payload_digest_is_stable(self):
        payload = _capture_payload()
        first = create_inventory_capture_envelope(
            payload,
            captured_at_utc="2026-08-30T00:00:00Z",
            host_summary="host-a",
            display_locations=(
                DisplayLocation(
                    "semantic_handler:tl.tileop.gemm",
                    "adapter",
                    "src/tilesight_for_tilelang/semantic_handler_registry.py",
                    10,
                    1,
                ),
            ),
        )
        second = create_inventory_capture_envelope(
            payload,
            captured_at_utc="2026-08-30T01:00:00Z",
            host_summary="host-b",
        )
        self.assertEqual(first.capture_digest, second.capture_digest)
        encoded = inventory_capture_to_payload(first)
        self.assertEqual(decode_inventory_capture(encoded), first)
        self.assertEqual(
            inventory_capture_to_payload(decode_inventory_capture(encoded)),
            encoded,
        )

    def test_capture_codec_rejects_unknown_schema_damage_and_non_json_values(self):
        envelope = create_inventory_capture_envelope(
            _capture_payload(), captured_at_utc="2026-08-30T00:00:00Z"
        )
        encoded = inventory_capture_to_payload(envelope)

        unknown = copy.deepcopy(encoded)
        unknown["unexpected"] = True
        with self.assertRaisesRegex(InventoryCodecError, "unexpected fields"):
            decode_inventory_capture(unknown)

        damaged = copy.deepcopy(encoded)
        damaged["payload"]["profile_id"] = "forged"
        with self.assertRaisesRegex(InventoryCodecError, "digest mismatch"):
            decode_inventory_capture(damaged)

        for version in ("2.0", "1.1", "0.9", "invalid"):
            changed = copy.deepcopy(encoded)
            changed["inventory_schema_version"] = version
            with self.subTest(version=version), self.assertRaises(InventoryCodecError):
                decode_inventory_capture(changed)

        non_json = copy.deepcopy(encoded)
        non_json["payload"]["observations"][0]["normalized_payload"]["cost"] = 1.5
        with self.assertRaisesRegex(InventoryCodecError, "normalized_payload"):
            decode_inventory_capture(non_json)

    def test_capture_mode_invariants_are_explicit(self):
        with self.assertRaisesRegex(ValueError, "published capture"):
            _capture_payload(mode=CaptureMode.PUBLISHED, diff_digest=_SHA_C)
        dirty_preview = _capture_payload(mode=CaptureMode.PREVIEW, diff_digest=_SHA_C)
        clean_preview = _capture_payload(mode=CaptureMode.PREVIEW)
        self.assertEqual(dirty_preview.worktree_diff_digest, _SHA_C)
        self.assertIsNone(clean_preview.worktree_diff_digest)

    def test_reconciliation_report_roundtrips_and_tracks_errors(self):
        issue = InventoryIssue(
            "INV_OBSERVED_UNOWNED",
            ReconciliationStatus.OBSERVED_UNOWNED,
            IssueSeverity.ERROR,
            "semantic_handler:tl.tileop.unknown",
            (),
            ("semantic_handler:tl.tileop.unknown",),
            "observed handler has no catalog owner",
        )
        report = ReconciliationReport(_SHA_C, _SHA_B, (), (issue,))
        self.assertFalse(report.valid)
        encoded = reconciliation_report_to_payload(report)
        self.assertEqual(decode_reconciliation_report(encoded), report)
        unknown = copy.deepcopy(encoded)
        unknown["issues"][0]["external_message"] = "unstable"
        with self.assertRaisesRegex(InventoryCodecError, "unexpected fields"):
            decode_reconciliation_report(unknown)

    def test_manifest_roundtrip_digest_and_mode_contracts(self):
        payload = _manifest_payload()
        envelope = create_compatibility_manifest_envelope(
            payload, generated_at_utc="2026-08-30T00:00:00Z"
        )
        encoded = compatibility_manifest_to_payload(envelope)
        self.assertEqual(decode_compatibility_manifest(encoded), envelope)
        damaged = copy.deepcopy(encoded)
        damaged["payload"]["target_architecture"] = "sm_100a"
        with self.assertRaisesRegex(InventoryCodecError, "digest mismatch"):
            decode_compatibility_manifest(damaged)
        unknown = copy.deepcopy(encoded)
        unknown["payload"]["unexpected"] = True
        with self.assertRaisesRegex(InventoryCodecError, "unexpected fields"):
            decode_compatibility_manifest(unknown)
        for version in ("2.0", "1.1", "0.9", "invalid"):
            changed = copy.deepcopy(encoded)
            changed["compatibility_manifest_schema_version"] = version
            with self.subTest(version=version), self.assertRaises(InventoryCodecError):
                decode_compatibility_manifest(changed)
        with self.assertRaisesRegex(ValueError, "published manifest"):
            _manifest_payload(mode=CaptureMode.PUBLISHED, diff_digest=_SHA_C)
        preview = _manifest_payload(mode=CaptureMode.PREVIEW, diff_digest=_SHA_C)
        self.assertEqual(preview.worktree_diff_digest, _SHA_C)

    def test_inventory_import_has_no_tilelang_cuda_or_test_side_effects(self):
        script = """
import sys
import tilesight_for_tilelang.catalog.inventory
for prefix in ('tilelang', 'torch', 'tests'):
    assert not any(name == prefix or name.startswith(prefix + '.') for name in sys.modules), prefix
"""
        environment = dict(os.environ)
        environment["PYTHONPATH"] = str(REPO_ROOT / "src")
        completed = subprocess.run(
            [sys.executable, "-c", script],
            cwd=REPO_ROOT,
            env=environment,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)


class ConditionEvaluatorTest(unittest.TestCase):
    _field_id = "FIELD.ANALYSIS.TARGET_ARCH.V1"
    _stage = EvidenceStage.ANALYSIS_INPUT

    def _predicate(self, operator, value):
        return RelationPredicate(self._field_id, operator, value, self._stage)

    def _evaluate(self, condition, evidence=()):
        return evaluate_condition(condition, STAGE_A_FIELDS, evidence)

    def test_scalar_operators_and_absent_evidence(self):
        present = (FieldEvidence(self._field_id, self._stage, "sm_90a"),)
        cases = (
            (self._predicate(PredicateOperator.EQ, "sm_90a"), ConditionResult.PROVED),
            (
                self._predicate(PredicateOperator.EQ, "sm_100a"),
                ConditionResult.DISPROVED,
            ),
            (self._predicate(PredicateOperator.NE, "sm_100a"), ConditionResult.PROVED),
            (
                self._predicate(PredicateOperator.IN, ("sm_100a", "sm_90a")),
                ConditionResult.PROVED,
            ),
            (
                self._predicate(PredicateOperator.IN, ("sm_100a",)),
                ConditionResult.DISPROVED,
            ),
            (self._predicate(PredicateOperator.EXISTS, None), ConditionResult.PROVED),
        )
        for condition, expected in cases:
            with self.subTest(condition=condition):
                self.assertIs(self._evaluate(condition, present), expected)
        self.assertIs(
            self._evaluate(self._predicate(PredicateOperator.EXISTS, None)),
            ConditionResult.UNRESOLVED,
        )

    def test_composites_use_strong_kleene_truth_tables(self):
        proved = Always()
        disproved = Not(Always())
        unresolved = self._predicate(PredicateOperator.EQ, "sm_90a")
        nodes = {
            ConditionResult.PROVED: proved,
            ConditionResult.DISPROVED: disproved,
            ConditionResult.UNRESOLVED: unresolved,
        }
        all_expected = {
            (ConditionResult.PROVED, ConditionResult.PROVED): ConditionResult.PROVED,
            (
                ConditionResult.PROVED,
                ConditionResult.DISPROVED,
            ): ConditionResult.DISPROVED,
            (
                ConditionResult.PROVED,
                ConditionResult.UNRESOLVED,
            ): ConditionResult.UNRESOLVED,
            (
                ConditionResult.DISPROVED,
                ConditionResult.PROVED,
            ): ConditionResult.DISPROVED,
            (
                ConditionResult.DISPROVED,
                ConditionResult.DISPROVED,
            ): ConditionResult.DISPROVED,
            (
                ConditionResult.DISPROVED,
                ConditionResult.UNRESOLVED,
            ): ConditionResult.DISPROVED,
            (
                ConditionResult.UNRESOLVED,
                ConditionResult.PROVED,
            ): ConditionResult.UNRESOLVED,
            (
                ConditionResult.UNRESOLVED,
                ConditionResult.DISPROVED,
            ): ConditionResult.DISPROVED,
            (
                ConditionResult.UNRESOLVED,
                ConditionResult.UNRESOLVED,
            ): ConditionResult.UNRESOLVED,
        }
        any_expected = {
            (left, right): (
                ConditionResult.PROVED
                if ConditionResult.PROVED in (left, right)
                else ConditionResult.DISPROVED
                if left is right is ConditionResult.DISPROVED
                else ConditionResult.UNRESOLVED
            )
            for left in nodes
            for right in nodes
        }
        for pair, expected in all_expected.items():
            with self.subTest(operator="all", states=pair):
                self.assertIs(
                    self._evaluate(AllOf(tuple(nodes[item] for item in pair))),
                    expected,
                )
        for pair, expected in any_expected.items():
            with self.subTest(operator="any", states=pair):
                self.assertIs(
                    self._evaluate(AnyOf(tuple(nodes[item] for item in pair))),
                    expected,
                )
        self.assertIs(self._evaluate(Not(unresolved)), ConditionResult.UNRESOLVED)

    def test_unknown_fields_invalid_registry_and_bad_evidence_fail_closed(self):
        unknown = RelationPredicate(
            "FIELD.ANALYSIS.UNKNOWN.V1",
            PredicateOperator.EQ,
            "sm_90a",
            self._stage,
        )
        with self.assertRaisesRegex(ConditionEvaluationError, "not defined"):
            self._evaluate(unknown)
        wrong_stage = RelationPredicate(
            self._field_id,
            PredicateOperator.EQ,
            "sm_90a",
            EvidenceStage.SEMANTIC_FACT,
        )
        with self.assertRaisesRegex(ConditionEvaluationError, "stage"):
            self._evaluate(wrong_stage)
        with self.assertRaisesRegex(ConditionEvaluationError, "value type"):
            self._evaluate(
                self._predicate(PredicateOperator.EQ, "sm_90a"),
                (FieldEvidence(self._field_id, self._stage, 90),),
            )
        duplicate = FieldEvidence(self._field_id, self._stage, "sm_90a")
        with self.assertRaisesRegex(ConditionEvaluationError, "duplicate"):
            self._evaluate(
                self._predicate(PredicateOperator.EQ, "sm_90a"),
                (duplicate, duplicate),
            )
        for version in ("2.0", "1.1", "invalid"):
            with (
                self.subTest(version=version),
                self.assertRaises(ConditionEvaluationError),
            ):
                evaluate_condition(
                    Always(),
                    STAGE_A_FIELDS,
                    (),
                    catalog_schema_version=version,
                )


if __name__ == "__main__":
    unittest.main()
