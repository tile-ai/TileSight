from __future__ import annotations

import copy
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from tilesight_for_tilelang.catalog import build_stage_a_catalog
from tilesight_for_tilelang.catalog.inventory import (
    CaptureMode,
    ConditionResult,
    FieldEvidence,
    InventoryCapturePayload,
    InventoryObservation,
    InventoryPolicy,
    InventoryProfileContract,
    ManifestValidationError,
    ObservationKind,
    ReconciliationStatus,
    RelationEvaluation,
    RequiredScannerContract,
    ScanCompleteness,
    ScannerRun,
    SourceEvidence,
    SourceRevision,
    build_compatibility_manifest,
    compatibility_manifest_to_payload,
    create_compatibility_manifest_envelope,
    create_inventory_capture_envelope,
    diff_compatibility_manifests,
    load_compatibility_manifest,
    reconcile_inventory,
    render_catalog_docs,
    summarize_reconciliation_issues,
    synchronize_catalog_docs,
)
from tilesight_for_tilelang.catalog.inventory.types import INVENTORY_SCHEMA_VERSION
from tilesight_for_tilelang.catalog.registry import CatalogRegistry
from tilesight_for_tilelang.catalog.types import (
    CATALOG_SCHEMA_VERSION,
    EvidenceStage,
    KernelGateDescriptor,
    TileLangSurface,
)

_SHA_A = "sha256:" + "a" * 64
_SHA_B = "sha256:" + "b" * 64
_ADAPTER_REVISION = "1" * 40
_TILELANG_REVISION = "2d63708c8ad57196051c4636a1167c5453c73a48"


def _evidence(
    *,
    repository: str = "adapter",
    revision: str = _ADAPTER_REVISION,
    path: str = "src/module.py",
    symbol: str = "symbol",
    digest: str = _SHA_A,
) -> SourceEvidence:
    return SourceEvidence(repository, revision, path, symbol, digest)


def _observation(
    kind: ObservationKind,
    subject: str,
    payload: tuple[tuple[str, object], ...],
    *,
    scanner_id: str = "scanner",
    evidence: tuple[SourceEvidence, ...] | None = None,
) -> InventoryObservation:
    return InventoryObservation(
        kind,
        subject,
        payload,
        evidence or (_evidence(),),
        scanner_id,
        "1.0",
    )


def _capture(
    catalog: CatalogRegistry,
    observations: tuple[InventoryObservation, ...],
    *,
    completeness: ScanCompleteness = ScanCompleteness.COMPLETE,
    mode: CaptureMode = CaptureMode.PREVIEW,
):
    by_scanner: dict[str, list[InventoryObservation]] = {}
    for item in observations:
        by_scanner.setdefault(item.scanner_id, []).append(item)
    if not by_scanner:
        by_scanner["scanner"] = []
    runs = tuple(
        ScannerRun(
            scanner_id,
            "1.0",
            f"scope.{scanner_id}",
            completeness,
            tuple(sorted(item.subject_key for item in items)),
            (),
        )
        for scanner_id, items in sorted(by_scanner.items())
    )
    payload = InventoryCapturePayload(
        INVENTORY_SCHEMA_VERSION,
        mode,
        _ADAPTER_REVISION,
        None,
        CATALOG_SCHEMA_VERSION,
        f"sha256:{catalog.snapshot_digest}",
        "tilelang-v0.1.12-sm90a-v1",
        (
            SourceRevision("adapter", _ADAPTER_REVISION),
            SourceRevision("tile-ai/tilelang", _TILELANG_REVISION),
        ),
        runs,
        tuple(sorted(observations, key=lambda item: item.identity)),
    )
    return create_inventory_capture_envelope(
        payload, captured_at_utc="2026-08-31T00:00:00Z"
    )


def _semantic_observation(call_identity: str = "tl.tileop.gemm"):
    return _observation(
        ObservationKind.SEMANTIC_HANDLER,
        f"semantic_handler:{call_identity}",
        (
            ("call_identity", call_identity),
            ("implementation_symbol", "adapter.handler"),
        ),
    )


def _component_observations(component):
    return tuple(
        _observation(
            ObservationKind.DECLARED_SYMBOL,
            f"declared_symbol:{component.id}:{role}:{symbol}",
            (
                ("component_id", component.id),
                ("component_kind", component.kind.value),
                ("contract_valid", True),
                ("role", role),
                ("symbol", symbol),
                ("symbol_kind", "callable"),
            ),
        )
        for role, symbol in (
            ("entrypoint", component.entrypoint_symbol),
            *(("implementation", item) for item in component.implementation_symbols),
        )
    )


def _locator_observation(locator):
    subject = (
        f"upstream_source_locator:{locator.repository}:{locator.revision}:"
        f"{locator.relative_path}:{locator.symbol}"
    )
    return _observation(
        ObservationKind.UPSTREAM_SOURCE_LOCATOR,
        subject,
        (
            ("anchor_kind", "synthetic"),
            ("anchors", ("anchor",)),
            ("file_digest", _SHA_B),
            ("locator_kind", locator.locator_kind),
            ("path", locator.relative_path),
            ("repository", locator.repository),
            ("revision", locator.revision),
            ("revision_verified", True),
            ("symbol", locator.symbol),
            ("symbol_verified", True),
        ),
        evidence=(
            _evidence(
                repository=locator.repository,
                revision=locator.revision,
                path=locator.relative_path,
                symbol=locator.symbol,
                digest=_SHA_B,
            ),
        ),
    )


def _mini_catalog():
    stage = build_stage_a_catalog()
    gemm = next(item for item in stage.surfaces() if item.id == "TL.SEM.GEMM.V1")
    assert type(gemm) is TileLangSurface
    component = stage.get_component("SEM.DECODER.GEMM.V1")
    gate = KernelGateDescriptor(
        "GATE.TEST.GEMM.V1",
        "tests.synthetic.gemm",
        (gemm.id,),
        (),
        (component.id,),
    )
    return CatalogRegistry((component, gemm, gate)), gemm, component


def _profile_for_capture(capture):
    observations_by_scanner = {
        run.scanner_id: tuple(
            sorted(
                {
                    item.kind
                    for item in capture.payload.observations
                    if item.scanner_id == run.scanner_id
                },
                key=lambda item: item.value,
            )
        )
        for run in capture.payload.scanner_runs
    }
    return InventoryProfileContract(
        capture.payload.profile_id,
        "sm_90a",
        "adapter",
        tuple(
            RequiredScannerContract(
                run.scanner_id,
                run.scanner_version,
                run.scope_id,
                observations_by_scanner[run.scanner_id]
                or (ObservationKind.SEMANTIC_HANDLER,),
            )
            for run in capture.payload.scanner_runs
        ),
    )


class ReconciliationPolicyTest(unittest.TestCase):
    def test_profile_not_capture_defines_required_scanner_contract(self):
        catalog, gemm, component = _mini_catalog()
        valid_capture = _capture(
            catalog,
            (
                _semantic_observation(),
                *_component_observations(component),
                *(_locator_observation(item) for item in gemm.authority_refs),
            ),
            mode=CaptureMode.PUBLISHED,
        )
        profile = _profile_for_capture(valid_capture)
        empty_payload = replace(valid_capture.payload, scanner_runs=(), observations=())
        empty_capture = create_inventory_capture_envelope(
            empty_payload, captured_at_utc="2026-08-31T00:00:00Z"
        )
        report = reconcile_inventory(empty_capture, catalog, profile=profile)
        self.assertFalse(report.valid)
        self.assertTrue(
            any(
                item.status is ReconciliationStatus.SCANNER_FAILED
                for item in report.issues
            )
        )
        with self.assertRaisesRegex(ManifestValidationError, "zero reconciliation"):
            build_compatibility_manifest(
                empty_capture,
                catalog,
                profile=profile,
                target_architecture="sm_90a",
                generated_at_utc="2026-08-31T00:00:00Z",
            )

    def test_capture_rejects_duplicate_scanner_id_across_scope_orderings(self):
        catalog, _, _ = _mini_catalog()
        capture = _capture(catalog, (_semantic_observation(),))
        original = capture.payload.scanner_runs[0]
        for scope in ("aaa.extra", "zzz.extra"):
            extra = ScannerRun(
                original.scanner_id,
                "9.9",
                scope,
                ScanCompleteness.COMPLETE,
                (),
                (),
            )
            runs = tuple(sorted((original, extra), key=lambda item: item.identity))
            with (
                self.subTest(scope=scope),
                self.assertRaisesRegex(ValueError, "unique scanner IDs"),
            ):
                replace(capture.payload, scanner_runs=runs)

    def test_capture_authority_is_shared_and_fail_closed(self):
        catalog, _, _ = _mini_catalog()
        capture = _capture(catalog, (_semantic_observation(),))
        profile = _profile_for_capture(capture)

        forged_digest = replace(capture, capture_digest=_SHA_B)
        with self.assertRaisesRegex(ValueError, "capture digest mismatch"):
            reconcile_inventory(forged_digest, catalog, profile=profile)

        wrong_schema = create_inventory_capture_envelope(
            replace(capture.payload, catalog_schema_version="9.9"),
            captured_at_utc=capture.captured_at_utc,
        )
        with self.assertRaisesRegex(ValueError, "catalog schema version"):
            reconcile_inventory(wrong_schema, catalog, profile=profile)
        with self.assertRaisesRegex(ManifestValidationError, "catalog schema version"):
            build_compatibility_manifest(
                wrong_schema,
                catalog,
                profile=profile,
                target_architecture="sm_90a",
                generated_at_utc="2026-08-31T00:00:00Z",
            )

        contradictory_source = create_inventory_capture_envelope(
            replace(
                capture.payload,
                source_revisions=(
                    SourceRevision("adapter", "3" * 40),
                    SourceRevision("tile-ai/tilelang", _TILELANG_REVISION),
                ),
            ),
            captured_at_utc=capture.captured_at_utc,
        )
        with self.assertRaisesRegex(ValueError, "profile repository"):
            reconcile_inventory(contradictory_source, catalog, profile=profile)

        tilelang_as_adapter = create_inventory_capture_envelope(
            replace(capture.payload, adapter_revision=_TILELANG_REVISION),
            captured_at_utc=capture.captured_at_utc,
        )
        with self.assertRaisesRegex(ValueError, "profile repository"):
            reconcile_inventory(tilelang_as_adapter, catalog, profile=profile)
        with self.assertRaisesRegex(ManifestValidationError, "profile repository"):
            build_compatibility_manifest(
                tilelang_as_adapter,
                catalog,
                profile=profile,
                target_architecture="sm_90a",
                generated_at_utc="2026-08-31T00:00:00Z",
            )

        observation = capture.payload.observations[0]
        mismatched_evidence = replace(
            observation,
            evidence=(replace(observation.evidence[0], revision="4" * 40),),
        )
        mismatched_capture = create_inventory_capture_envelope(
            replace(capture.payload, observations=(mismatched_evidence,)),
            captured_at_utc=capture.captured_at_utc,
        )
        with self.assertRaisesRegex(ValueError, "evidence revision"):
            reconcile_inventory(mismatched_capture, catalog, profile=profile)

    def test_projector_unowned_and_unresolved_are_fail_closed(self):
        catalog, _, _ = _mini_catalog()
        unowned = _observation(
            ObservationKind.PROJECTOR_REFERENCE,
            "projector_reference:unknown",
            (
                ("component_id", None),
                ("evidence_status", "resolved"),
                ("reference_kind", "direct_call"),
                ("root_symbol", "root"),
                ("symbol", "unknown"),
            ),
        )
        capture = _capture(catalog, (unowned,))
        report = reconcile_inventory(
            capture, catalog, profile=_profile_for_capture(capture)
        )
        issue = next(
            item for item in report.issues if item.subject_key == unowned.subject_key
        )
        self.assertEqual(issue.severity.value, "error")

        unresolved = replace(
            unowned,
            subject_key="projector_reference:unresolved",
            normalized_payload=(
                ("component_id", None),
                ("evidence_status", "unresolved"),
                ("reference_kind", "dynamic_call"),
                ("root_symbol", "root"),
                ("symbol", None),
            ),
        )
        unresolved_capture = _capture(catalog, (unresolved,))
        unresolved_report = reconcile_inventory(
            unresolved_capture,
            catalog,
            profile=_profile_for_capture(unresolved_capture),
        )
        unresolved_issue = next(
            item
            for item in unresolved_report.issues
            if item.subject_key == unresolved.subject_key
        )
        self.assertEqual(
            unresolved_issue.status, ReconciliationStatus.EVIDENCE_UNRESOLVED
        )
        self.assertEqual(unresolved_issue.severity.value, "error")

    def test_observed_unowned_and_declared_unobserved_are_central_errors(self):
        catalog, _, _ = _mini_catalog()
        capture = _capture(catalog, (_semantic_observation("tl.tileop.unknown"),))
        report = reconcile_inventory(
            capture, catalog, profile=_profile_for_capture(capture)
        )
        statuses = {item.status for item in report.issues}
        self.assertIn(ReconciliationStatus.OBSERVED_UNOWNED, statuses)
        self.assertIn(ReconciliationStatus.DECLARED_UNOBSERVED, statuses)
        self.assertFalse(report.valid)

    def test_duplicate_selector_catalog_is_rejected_before_reconciliation(self):
        _catalog, gemm, component = _mini_catalog()
        duplicate = replace(gemm, id="TL.SEM.GEMM_DUPLICATE.V1")
        ambiguous = CatalogRegistry((component, gemm, duplicate))
        capture = _capture(ambiguous, (_semantic_observation(),))
        with self.assertRaisesRegex(ValueError, "SELECTOR_OWNER_DUPLICATE"):
            reconcile_inventory(
                capture, ambiguous, profile=_profile_for_capture(capture)
            )

    def test_same_subject_conflicting_payload_is_drift(self):
        catalog, _, _ = _mini_catalog()
        first = _semantic_observation()
        second = replace(
            first,
            scanner_id="scanner.two",
            normalized_payload=(
                ("call_identity", "tl.tileop.gemm"),
                ("implementation_symbol", "adapter.other_handler"),
            ),
        )
        capture = _capture(catalog, (first, second))
        report = reconcile_inventory(
            capture, catalog, profile=_profile_for_capture(capture)
        )
        self.assertTrue(
            any(
                item.status is ReconciliationStatus.PAYLOAD_DRIFT
                for item in report.issues
            )
        )

    def test_required_partial_scanner_blocks_publication(self):
        catalog, _, _ = _mini_catalog()
        capture = _capture(
            catalog,
            (_semantic_observation(),),
            completeness=ScanCompleteness.PARTIAL,
        )
        profile = _profile_for_capture(capture)
        policy = InventoryPolicy(profile)
        report = reconcile_inventory(capture, catalog, profile=profile, policy=policy)
        self.assertTrue(
            any(
                item.status is ReconciliationStatus.SCANNER_FAILED
                for item in report.issues
            )
        )

    def test_issue_summary_collapses_raw_debt_without_discarding_it(self):
        catalog, _, _ = _mini_catalog()
        observations = (
            _observation(
                ObservationKind.ARTIFACT_PATTERN_CANDIDATE,
                "artifact_pattern_candidate:a",
                (("pattern", "a"),),
            ),
            _observation(
                ObservationKind.ARTIFACT_PATTERN_CANDIDATE,
                "artifact_pattern_candidate:b",
                (("pattern", "b"),),
            ),
        )
        capture = _capture(catalog, observations)
        report = reconcile_inventory(
            capture, catalog, profile=_profile_for_capture(capture)
        )
        groups = summarize_reconciliation_issues(report, capture)
        candidate = next(
            item
            for item in groups
            if item.observation_kind == "artifact_pattern_candidate"
        )
        self.assertEqual(candidate.count, 2)
        self.assertEqual(len(report.issues), sum(item.count for item in groups))


class ManifestTest(unittest.TestCase):
    def _valid_inputs(self, *, mode: CaptureMode = CaptureMode.PUBLISHED):
        catalog, gemm, component = _mini_catalog()
        observations = (
            _semantic_observation(),
            *_component_observations(component),
            *(_locator_observation(item) for item in gemm.authority_refs),
        )
        capture = _capture(catalog, observations, mode=mode)
        profile = _profile_for_capture(capture)
        report = reconcile_inventory(capture, catalog, profile=profile)
        self.assertTrue(report.valid, report.issues)
        return catalog, capture, profile, report

    def test_manifest_build_load_and_payload_are_deterministic(self):
        catalog, capture, profile, _report = self._valid_inputs()
        first = build_compatibility_manifest(
            capture,
            catalog,
            profile=profile,
            target_architecture="sm_90a",
            generated_at_utc="2026-08-31T00:00:00Z",
        )
        second = build_compatibility_manifest(
            capture,
            catalog,
            profile=profile,
            target_architecture="sm_90a",
            generated_at_utc="2026-08-31T01:00:00Z",
        )
        self.assertEqual(first.manifest_digest, second.manifest_digest)
        self.assertEqual(first.payload, second.payload)
        encoded = compatibility_manifest_to_payload(first)
        self.assertEqual(
            load_compatibility_manifest(
                encoded,
                catalog,
                capture=capture,
                profile=profile,
                require_published=True,
            ),
            first,
        )

    def test_manifest_rejects_errors_preview_and_digest_mismatches(self):
        catalog, capture, profile, _report = self._valid_inputs()
        manifest = build_compatibility_manifest(
            capture,
            catalog,
            profile=profile,
            target_architecture="sm_90a",
            generated_at_utc="2026-08-31T00:00:00Z",
        )
        encoded = compatibility_manifest_to_payload(manifest)
        damaged = copy.deepcopy(encoded)
        damaged["payload"]["target_architecture"] = "sm_100a"
        with self.assertRaises(ManifestValidationError):
            load_compatibility_manifest(
                damaged, catalog, capture=capture, profile=profile
            )
        forged_envelope = replace(manifest, manifest_digest=_SHA_A)
        with self.assertRaises(ManifestValidationError):
            load_compatibility_manifest(
                forged_envelope, catalog, capture=capture, profile=profile
            )
        forged_capture = replace(capture, capture_digest=_SHA_A)
        with self.assertRaises(ManifestValidationError):
            load_compatibility_manifest(
                manifest, catalog, capture=forged_capture, profile=profile
            )
        empty_proofs_payload = replace(manifest.payload, surface_proofs=())
        empty_proofs = create_compatibility_manifest_envelope(
            empty_proofs_payload, generated_at_utc=manifest.generated_at_utc
        )
        with self.assertRaisesRegex(ManifestValidationError, "surface proof set"):
            load_compatibility_manifest(
                empty_proofs, catalog, capture=capture, profile=profile
            )
        wrong_capture_payload = replace(
            manifest.payload, inventory_capture_digest=_SHA_A
        )
        wrong_capture_manifest = create_compatibility_manifest_envelope(
            wrong_capture_payload, generated_at_utc=manifest.generated_at_utc
        )
        with self.assertRaisesRegex(ManifestValidationError, "capture digest"):
            load_compatibility_manifest(
                wrong_capture_manifest, catalog, capture=capture, profile=profile
            )
        other = CatalogRegistry(())
        with self.assertRaisesRegex(ManifestValidationError, "catalog snapshot"):
            load_compatibility_manifest(
                encoded, other, capture=capture, profile=profile
            )

        preview_catalog, preview_capture, preview_profile, _preview_report = (
            self._valid_inputs(mode=CaptureMode.PREVIEW)
        )
        preview = build_compatibility_manifest(
            preview_capture,
            preview_catalog,
            profile=preview_profile,
            target_architecture="sm_90a",
            generated_at_utc="2026-08-31T00:00:00Z",
        )
        with self.assertRaisesRegex(ManifestValidationError, "preview"):
            load_compatibility_manifest(
                preview,
                preview_catalog,
                capture=preview_capture,
                profile=preview_profile,
                require_published=True,
            )

        bad_capture = _capture(
            catalog,
            (_semantic_observation("tl.tileop.unknown"),),
            mode=CaptureMode.PUBLISHED,
        )
        bad_profile = _profile_for_capture(bad_capture)
        with self.assertRaisesRegex(ManifestValidationError, "zero reconciliation"):
            build_compatibility_manifest(
                bad_capture,
                catalog,
                profile=bad_profile,
                target_architecture="sm_90a",
                generated_at_utc="2026-08-31T00:00:00Z",
            )

        with self.assertRaisesRegex(ManifestValidationError, "conflicts"):
            build_compatibility_manifest(
                capture,
                catalog,
                profile=profile,
                target_architecture="sm_90a",
                generated_at_utc="2026-08-31T00:00:00Z",
                field_evidence=(
                    FieldEvidence(
                        "FIELD.ANALYSIS.TARGET_ARCH.V1",
                        EvidenceStage.ANALYSIS_INPUT,
                        "sm_100a",
                    ),
                ),
            )

    def test_structural_diff_ignores_envelope_time_but_reports_payload_change(self):
        catalog, capture, profile, _report = self._valid_inputs()
        first = build_compatibility_manifest(
            capture,
            catalog,
            profile=profile,
            target_architecture="sm_90a",
            generated_at_utc="2026-08-31T00:00:00Z",
        )
        same = replace(first, generated_at_utc="2026-08-31T02:00:00Z")
        self.assertTrue(diff_compatibility_manifests(first, same).empty)
        changed_proof = replace(
            first.payload.surface_proofs[0],
            evidence_digests=(_SHA_A,),
        )
        changed_payload = replace(first.payload, surface_proofs=(changed_proof,))
        changed = replace(first, payload=changed_payload)
        diff = diff_compatibility_manifests(first, changed)
        self.assertEqual(len(diff.changes), 1)
        self.assertEqual(diff.changes[0].category, "surface_proof")

        relation_proved = RelationEvaluation("REL.TEST.V1", ConditionResult.PROVED, ())
        relation_disproved = replace(relation_proved, result=ConditionResult.DISPROVED)
        before_relation = replace(
            first,
            payload=replace(first.payload, relation_evaluations=(relation_proved,)),
        )
        after_relation = replace(
            first,
            payload=replace(first.payload, relation_evaluations=(relation_disproved,)),
        )
        relation_diff = diff_compatibility_manifests(before_relation, after_relation)
        self.assertTrue(
            any(
                item.category == "relation_evaluation" for item in relation_diff.changes
            )
        )

    def test_generated_docs_are_deterministic_and_check_detects_edits(self):
        catalog, capture, profile, _report = self._valid_inputs()
        manifest = build_compatibility_manifest(
            capture,
            catalog,
            profile=profile,
            target_architecture="sm_90a",
            generated_at_utc="2026-08-31T00:00:00Z",
        )
        first = render_catalog_docs(catalog, manifest)
        second = render_catalog_docs(
            catalog, replace(manifest, generated_at_utc="later")
        )
        self.assertEqual(first, second)
        self.assertNotIn("2026-08-31", first.surface_matrix)
        self.assertNotIn(str(REPO_ROOT), first.surface_matrix)
        self.assertIn("| Revision |", first.surface_matrix)
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            synchronize_catalog_docs(root, first, check=False)
            synchronize_catalog_docs(root, first, check=True)
            surface = root / "docs/generated/tilelang-surface-matrix-cn.md"
            surface.write_text(
                surface.read_text(encoding="utf-8") + "manual\n", encoding="utf-8"
            )
            with self.assertRaisesRegex(ValueError, "INV_GENERATED_DOC_STALE"):
                synchronize_catalog_docs(root, first, check=True)


if __name__ == "__main__":
    unittest.main()
