from __future__ import annotations

import json
import unittest
from copy import deepcopy
from pathlib import Path

from tilesight_for_tilelang.contracts import byte_digest, content_digest
from tilesight_for_tilelang.coverage_contracts import stage0_baseline_from_payload
from tilesight_for_tilelang.coverage_stagef import (
    StageFRepairKind,
    stagef_delta_from_payload,
)

ROOT = Path(__file__).resolve().parents[1]
MANIFESTS = ROOT / "docs" / "manifests"


def _envelopes() -> tuple[dict, dict]:
    stage0 = json.loads(
        (MANIFESTS / "tileops-latency-stage0-baseline.json").read_text(encoding="utf-8")
    )
    stagef = json.loads(
        (MANIFESTS / "tileops-latency-stagef-delta.json").read_text(encoding="utf-8")
    )
    return stage0, stagef


def _canonical(value: object) -> str:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    )


def _replace_capture(payload: dict, capture: dict) -> None:
    payload["capture_identity_projection_payload"] = _canonical(capture)
    payload["capture_identity_projection_digest"] = content_digest(capture)


def _repair_for_row(payload: dict, row: dict) -> dict:
    kernel_class = row["kernel_class"]
    return next(
        item
        for item in payload["repairs"]
        if item["compiled"]["entry_attempt"]["kernel_class"] == kernel_class
    )


class CoverageStageFContractTests(unittest.TestCase):
    def _decode(self):
        stage0_envelope, stagef_envelope = _envelopes()
        self.assertEqual(
            stage0_envelope["payload_digest"],
            content_digest(stage0_envelope["payload"]),
        )
        self.assertEqual(
            stagef_envelope["payload_digest"],
            content_digest(stagef_envelope["payload"]),
        )
        stage0 = stage0_baseline_from_payload(stage0_envelope["payload"])
        return stage0, stagef_delta_from_payload(stagef_envelope["payload"], stage0)

    def test_manifest_round_trip_and_exact_transition_counts(self) -> None:
        stage0, delta = self._decode()
        self.assertEqual(len(delta.repairs), 13)
        self.assertEqual(
            {item.failure_digest for item in delta.repairs},
            {item.digest for item in stage0.adapter_hard_failures},
        )
        self.assertEqual(
            sum(item.replacement_entry is not None for item in delta.repairs), 9
        )
        self.assertEqual(
            sum(item.prior_compiled is not None for item in delta.repairs), 4
        )
        self.assertEqual(len(delta.added_request_digests), 9)
        self.assertEqual(len(delta.retained_request_digests), 4)
        self.assertEqual(len(delta.added_launches), 9)
        self.assertEqual(len(delta.added_subject_resolutions), 9)
        self.assertEqual(len(delta.added_launch_projections), 536)
        self.assertNotIn(
            "tileops.kernels.gemm.BmmFp8Kernel",
            {item.compiled.entry_attempt.kernel_class for item in delta.repairs},
        )

    def test_repairs_are_systemic_and_semantic_facts_are_typed(self) -> None:
        _, delta = self._decode()
        kinds = [item.repair_kind for item in delta.repairs]
        self.assertEqual(kinds.count(StageFRepairKind.SIGNATURE_PROJECTION), 9)
        self.assertEqual(kinds.count(StageFRepairKind.FLOAT8_LITERAL_CODEC), 2)
        self.assertEqual(kinds.count(StageFRepairKind.CALL_SEMANTIC_DESCRIPTOR), 1)
        self.assertEqual(kinds.count(StageFRepairKind.MMA_POLICY_SELECTION), 1)
        payload = delta.to_payload()
        self.assertEqual(payload["counts"]["added_call_occurrences"], 108)
        self.assertEqual(payload["counts"]["added_access_occurrences"], 243)
        self.assertEqual(payload["counts"]["added_effect_occurrences"], 176)
        self.assertTrue(all(item.overall_status == "partial" for item in delta.repairs))

    def test_manifest_binds_current_producer_sources(self) -> None:
        _, delta = self._decode()
        for relative_path, expected_digest in delta.source_file_digests:
            self.assertEqual(
                byte_digest((ROOT / relative_path).read_bytes()),
                expected_digest,
                relative_path,
            )

    def test_producer_projector_and_registry_contracts_are_exact(self) -> None:
        stage0_envelope, stagef_envelope = _envelopes()
        stage0 = stage0_baseline_from_payload(stage0_envelope["payload"])
        payload = deepcopy(stagef_envelope["payload"])
        payload["source_file_digests"] = payload["source_file_digests"][:1]
        with self.assertRaisesRegex(ValueError, "producer source set"):
            stagef_delta_from_payload(payload, stage0)
        payload = deepcopy(stagef_envelope["payload"])
        payload["occurrence_projector_version"] = "foreign"
        with self.assertRaisesRegex(ValueError, "projector identity"):
            stagef_delta_from_payload(payload, stage0)
        payload = deepcopy(stagef_envelope["payload"])
        payload["launch_projector_id"] = "foreign"
        with self.assertRaisesRegex(ValueError, "projector identity"):
            stagef_delta_from_payload(payload, stage0)
        payload = deepcopy(stagef_envelope["payload"])
        payload["call_registry_snapshot_digest"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "registry snapshot"):
            stagef_delta_from_payload(payload, stage0)

    def test_compact_capture_digest_cannot_be_forged(self) -> None:
        stage0_envelope, stagef_envelope = _envelopes()
        stage0 = stage0_baseline_from_payload(stage0_envelope["payload"])
        payload = deepcopy(stagef_envelope["payload"])
        payload["capture_identity_projection_digest"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "capture identity projection"):
            stagef_delta_from_payload(payload, stage0)

    def test_two_raw_captures_have_distinct_bytes_but_one_identity(self) -> None:
        _, envelope = _envelopes()
        captures = envelope["source_artifacts"]["fresh_captures"]
        self.assertEqual(len(captures), 2)
        self.assertNotEqual(captures[0]["byte_digest"], captures[1]["byte_digest"])
        self.assertEqual(
            captures[0]["identity_projection_digest"],
            captures[1]["identity_projection_digest"],
        )

    def test_omitting_one_pending_occurrence_is_rejected(self) -> None:
        stage0_envelope, stagef_envelope = _envelopes()
        stage0 = stage0_baseline_from_payload(stage0_envelope["payload"])
        payload = deepcopy(stagef_envelope["payload"])
        payload["repairs"].pop()
        with self.assertRaisesRegex(ValueError, "exact 13-occurrence"):
            stagef_delta_from_payload(payload, stage0)

    def test_complete_or_unsupported_escape_is_rejected(self) -> None:
        stage0_envelope, stagef_envelope = _envelopes()
        stage0 = stage0_baseline_from_payload(stage0_envelope["payload"])
        payload = deepcopy(stagef_envelope["payload"])
        payload["repairs"][0]["overall_status"] = "complete"
        with self.assertRaisesRegex(ValueError, "must not claim complete"):
            stagef_delta_from_payload(payload, stage0)

    def test_repair_kind_is_derived_from_frozen_failure(self) -> None:
        stage0_envelope, stagef_envelope = _envelopes()
        stage0 = stage0_baseline_from_payload(stage0_envelope["payload"])
        payload = deepcopy(stagef_envelope["payload"])
        repair = next(
            item
            for item in payload["repairs"]
            if item["repair_kind"] == "float8_literal_codec"
        )
        repair["repair_kind"] = "mma_policy_selection"
        with self.assertRaisesRegex(ValueError, "repair kind contradicts"):
            stagef_delta_from_payload(payload, stage0)

    def test_live_binder_candidate_must_project_the_frozen_specialization(self) -> None:
        stage0_envelope, stagef_envelope = _envelopes()
        stage0 = stage0_baseline_from_payload(stage0_envelope["payload"])
        payload = deepcopy(stagef_envelope["payload"])
        repair = next(
            item
            for item in payload["repairs"]
            if "threads_arg"
            in json.loads(item["entry_resolution_payload"])["candidates"][0][
                "builder_kwargs"
            ]
        )
        resolution = json.loads(repair["entry_resolution_payload"])
        resolution["candidates"][0]["builder_kwargs"]["threads_arg"] = 1
        repair["entry_resolution_payload"] = json.dumps(
            resolution,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
        )
        repair["entry_resolution_digest"] = content_digest(resolution)
        capture = json.loads(payload["capture_identity_projection_payload"])
        capture_row = next(
            item
            for item in capture["records"]
            if item["kernel_class"]
            == repair["compiled"]["entry_attempt"]["kernel_class"]
        )
        capture_row["entry_resolution"] = resolution
        payload["capture_identity_projection_payload"] = json.dumps(
            capture,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
        )
        payload["capture_identity_projection_digest"] = content_digest(capture)
        with self.assertRaisesRegex(
            ValueError, "unrelated|preserve frozen specialization"
        ):
            stagef_delta_from_payload(payload, stage0)

    def test_full_profile_status_and_identity_are_replayed(self) -> None:
        stage0_envelope, stagef_envelope = _envelopes()
        stage0 = stage0_baseline_from_payload(stage0_envelope["payload"])
        mutations = (
            ("primfunc_digest", "0" * 64),
            ("entry_id", "tke1:" + "0" * 64),
            ("overall_status", "complete"),
        )
        for field, value in mutations:
            with self.subTest(field=field):
                payload = deepcopy(stagef_envelope["payload"])
                capture = json.loads(payload["capture_identity_projection_payload"])
                row = capture["records"][0]
                row["candidate_profiles"][0][field] = value
                repair = _repair_for_row(payload, row)
                repair["capture_record_digest"] = content_digest(row)
                _replace_capture(payload, capture)
                with self.assertRaises(ValueError):
                    stagef_delta_from_payload(payload, stage0)
        payload = deepcopy(stagef_envelope["payload"])
        capture = json.loads(payload["capture_identity_projection_payload"])
        row = capture["records"][0]
        semantic_stage = next(
            item
            for item in row["candidate_profiles"][0]["stages"]
            if item["stage"] == "semantic"
        )
        semantic_stage["status"] = "failed"
        _repair_for_row(payload, row)["capture_record_digest"] = content_digest(row)
        _replace_capture(payload, capture)
        with self.assertRaisesRegex(ValueError, "stage status"):
            stagef_delta_from_payload(payload, stage0)

    def test_resolution_envelope_is_exact_and_raw_only_fields_are_excluded(
        self,
    ) -> None:
        stage0_envelope, stagef_envelope = _envelopes()
        stage0 = stage0_baseline_from_payload(stage0_envelope["payload"])
        canonical_capture = json.loads(
            stagef_envelope["payload"]["capture_identity_projection_payload"]
        )
        for row in canonical_capture["records"]:
            for profile in row["candidate_profiles"]:
                self.assertNotIn("readiness", profile)
                self.assertTrue(
                    all("diagnostics" not in item for item in profile["stages"])
                )
        for field in (
            "schema_version",
            "provider_id",
            "provider_version",
            "tileops_revision",
        ):
            with self.subTest(field=field):
                payload = deepcopy(stagef_envelope["payload"])
                capture = json.loads(payload["capture_identity_projection_payload"])
                row = capture["records"][0]
                row["entry_resolution"][field] = "forged"
                repair = _repair_for_row(payload, row)
                repair["capture_record_digest"] = content_digest(row)
                repair["entry_resolution_payload"] = _canonical(row["entry_resolution"])
                repair["entry_resolution_digest"] = content_digest(
                    row["entry_resolution"]
                )
                _replace_capture(payload, capture)
                with self.assertRaisesRegex(ValueError, "entry resolution"):
                    stagef_delta_from_payload(payload, stage0)

    def test_capture_envelope_and_contract_order_are_canonical(self) -> None:
        stage0_envelope, stagef_envelope = _envelopes()
        stage0 = stage0_baseline_from_payload(stage0_envelope["payload"])
        for field, value in (("pytest_exitstatus", 1), ("record_count", 999)):
            with self.subTest(field=field):
                payload = deepcopy(stagef_envelope["payload"])
                capture = json.loads(payload["capture_identity_projection_payload"])
                capture[field] = value
                _replace_capture(payload, capture)
                with self.assertRaisesRegex(ValueError, "contract envelope"):
                    stagef_delta_from_payload(payload, stage0)

        payload = deepcopy(stagef_envelope["payload"])
        capture = json.loads(payload["capture_identity_projection_payload"])
        capture["foreign"] = "x"
        _replace_capture(payload, capture)
        with self.assertRaisesRegex(ValueError, "contract envelope"):
            stagef_delta_from_payload(payload, stage0)

        payload = deepcopy(stagef_envelope["payload"])
        capture = json.loads(payload["capture_identity_projection_payload"])
        capture["records"].reverse()
        _replace_capture(payload, capture)
        with self.assertRaisesRegex(ValueError, "canonically ordered"):
            stagef_delta_from_payload(payload, stage0)

        payload = deepcopy(stagef_envelope["payload"])
        capture = json.loads(payload["capture_identity_projection_payload"])
        row = capture["records"][0]
        row["candidate_profiles"][0]["stages"].reverse()
        _repair_for_row(payload, row)["capture_record_digest"] = content_digest(row)
        _replace_capture(payload, capture)
        with self.assertRaisesRegex(ValueError, "stage order"):
            stagef_delta_from_payload(payload, stage0)

    def test_entry_authority_and_provider_ids_cannot_be_coordinately_forged(
        self,
    ) -> None:
        stage0_envelope, stagef_envelope = _envelopes()
        stage0 = stage0_baseline_from_payload(stage0_envelope["payload"])
        payload = deepcopy(stagef_envelope["payload"])
        authority = json.loads(payload["entry_provider_authority_payload"])
        row = next(
            item
            for item in authority["records"]
            if item["resolution"].get("candidates")
        )
        candidate = row["resolution"]["candidates"][0]
        candidate["source_surface_id"] = "forged.surface"
        candidate["identity_payload"]["source_surface_id"] = "forged.surface"
        for evidence in candidate["evidence"]:
            evidence["source_surface_id"] = "forged.surface"
        payload["entry_provider_authority_payload"] = _canonical(authority)
        payload["entry_provider_authority_digest"] = content_digest(authority)
        with self.assertRaisesRegex(ValueError, "authority contradicts Stage 0"):
            stagef_delta_from_payload(payload, stage0)

    def test_actual_roots_and_repeated_binding_drive_typed_products(self) -> None:
        stage0_envelope, stagef_envelope = _envelopes()
        stage0 = stage0_baseline_from_payload(stage0_envelope["payload"])
        for roots in (["region:forged"], ["region:a", "region:b"]):
            with self.subTest(root_count=len(roots)):
                payload = deepcopy(stagef_envelope["payload"])
                capture = json.loads(payload["capture_identity_projection_payload"])
                row = next(
                    item
                    for item in capture["records"]
                    if json.loads(
                        _repair_for_row(payload, item)["semantic_universe_payload"]
                    )["native_root_region_ids"]
                    == []
                    and _repair_for_row(payload, item)["prior_compiled"] is None
                )
                profile = row["candidate_profiles"][0]
                profile["semantic_universe"]["native_root_region_ids"] = roots
                repair = _repair_for_row(payload, row)
                repair["capture_record_digest"] = content_digest(row)
                repair["semantic_universe_payload"] = _canonical(
                    profile["semantic_universe"]
                )
                repair["semantic_universe_digest"] = content_digest(
                    profile["semantic_universe"]
                )
                _replace_capture(payload, capture)
                with self.assertRaisesRegex(ValueError, "subject state|canonical"):
                    stagef_delta_from_payload(payload, stage0)

        payload = deepcopy(stagef_envelope["payload"])
        capture = json.loads(payload["capture_identity_projection_payload"])
        row = next(
            item
            for item in capture["records"]
            if _repair_for_row(payload, item)["prior_compiled"] is None
        )
        profile = row["candidate_profiles"][0]
        launch = profile["semantic_universe"]["launch"]
        launch["block_axes"].append(deepcopy(launch["block_axes"][0]))
        launch["topology_kind"] = "review_candidate_multi"
        repair = _repair_for_row(payload, row)
        repair["capture_record_digest"] = content_digest(row)
        repair["semantic_universe_payload"] = _canonical(profile["semantic_universe"])
        repair["semantic_universe_digest"] = content_digest(
            profile["semantic_universe"]
        )
        _replace_capture(payload, capture)
        with self.assertRaisesRegex(ValueError, "unreviewed multi-launch"):
            stagef_delta_from_payload(payload, stage0)

    def test_launch_resolution_and_owner_projection_cannot_disappear(self) -> None:
        stage0_envelope, stagef_envelope = _envelopes()
        stage0 = stage0_baseline_from_payload(stage0_envelope["payload"])
        for field, message in (
            ("added_launches", "single launch evidence|launch delta"),
            (
                "added_subject_resolutions",
                "subject state|subject-resolution delta",
            ),
            ("added_launch_projections", "launch projections"),
        ):
            with self.subTest(field=field):
                payload = deepcopy(stagef_envelope["payload"])
                payload[field].pop()
                with self.assertRaisesRegex(ValueError, message):
                    stagef_delta_from_payload(payload, stage0)
        payload = deepcopy(stagef_envelope["payload"])
        payload["unsupported_failure_digests"] = [
            payload["repairs"][0]["failure_digest"]
        ]
        with self.assertRaisesRegex(ValueError, "stale or non-canonical"):
            stagef_delta_from_payload(payload, stage0)

    def test_semantic_fact_omission_cannot_be_hidden_by_rehashing_raw_evidence(
        self,
    ) -> None:
        stage0_envelope, stagef_envelope = _envelopes()
        stage0 = stage0_baseline_from_payload(stage0_envelope["payload"])
        payload = deepcopy(stagef_envelope["payload"])
        repair = next(
            item
            for item in payload["repairs"]
            if json.loads(item["semantic_universe_payload"])["accesses"]
        )
        universe = json.loads(repair["semantic_universe_payload"])
        universe["accesses"].pop()
        repair["semantic_universe_payload"] = json.dumps(
            universe,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
        )
        repair["semantic_universe_digest"] = content_digest(universe)
        with self.assertRaisesRegex(ValueError, "do not project their raw evidence"):
            stagef_delta_from_payload(payload, stage0)


if __name__ == "__main__":
    unittest.main()
