from __future__ import annotations

import json
import shutil
import tempfile
import unittest
from collections import Counter
from copy import deepcopy
from dataclasses import replace
from pathlib import Path

from tilesight_for_tilelang.call_match_catalog import CALL_MATCH_CONTEXT_PAYLOADS
from tilesight_for_tilelang.call_semantics import DEFAULT_CALL_SEMANTIC_REGISTRY
from tilesight_for_tilelang.contracts import byte_digest, content_digest
from tilesight_for_tilelang.coverage_contracts import stage0_baseline_from_payload
from tilesight_for_tilelang.coverage_stageb import (
    CallDeltaDisposition,
    RequestSemanticDisposition,
    _call_source_region,
    _lowest_common_region,
    _source_region_intervals,
    required_stageb_producer_paths,
    stageb_closure_from_payload,
)
from tilesight_for_tilelang.coverage_stagef import stagef_delta_from_payload

ROOT = Path(__file__).resolve().parents[1]
MANIFESTS = ROOT / "docs" / "manifests"


class CoverageStageBContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.stage0_envelope = json.loads(
            (MANIFESTS / "tileops-latency-stage0-baseline.json").read_text(
                encoding="utf-8"
            )
        )
        cls.stagef_envelope = json.loads(
            (MANIFESTS / "tileops-latency-stagef-delta.json").read_text(
                encoding="utf-8"
            )
        )
        cls.stageb_envelope = json.loads(
            (MANIFESTS / "tileops-latency-stageb-closure.json").read_text(
                encoding="utf-8"
            )
        )
        cls.stage0 = stage0_baseline_from_payload(cls.stage0_envelope["payload"])
        cls.stagef = stagef_delta_from_payload(
            cls.stagef_envelope["payload"], cls.stage0
        )
        cls.closure = stageb_closure_from_payload(
            cls.stageb_envelope["payload"],
            stage0=cls.stage0,
            stagef=cls.stagef,
            expected_payload_digest=cls.stageb_envelope["payload_digest"],
            expected_capture_projection_digest=cls.stageb_envelope["source_artifacts"][
                "contract_projection_digest"
            ],
            producer_root=ROOT,
        )

    def test_manifest_round_trip_and_exact_partition_counts(self) -> None:
        self.assertEqual(
            self.stageb_envelope["payload_digest"],
            content_digest(self.stageb_envelope["payload"]),
        )
        self.assertEqual(
            self.stageb_envelope["payload"]["counts"],
            {
                "derived_accesses": 10,
                "latest_accesses": 3473,
                "latest_calls": 1334,
                "requests": 165,
                "retained_calls": 1334,
                "reviewed_multi_requests": 10,
                "reviewed_true_extern_requests": 0,
                "source_accesses": 3473,
                "source_calls": 1334,
                "superseded_calls": 0,
                "target_supported_requests": 155,
            },
        )

    def test_latest_call_universe_is_closed_without_opaque_semantics(self) -> None:
        changed = []
        for record in self.closure.call_records:
            source = json.loads(record.source_call_payload)
            normalized = json.loads(record.normalized_call_payload)
            self.assertEqual(record.disposition, CallDeltaDisposition.RETAINED)
            self.assertEqual(normalized["resolution"], "exact")
            self.assertNotIn("opaque", normalized["effect_set"])
            if source != normalized:
                changed.append(record)
                self.assertEqual(source["resolution"], "opaque")
                self.assertEqual(source["effect_set"], ["opaque"])
        # Stage B semantics are now consumed by the production extractor, so
        # the fresh capture is already exact and closure performs no offline
        # opaque-to-exact rewrite.
        self.assertEqual(changed, [])

    def test_atomic_calls_produce_typed_access_supersession(self) -> None:
        self.assertEqual(len(self.closure.derived_access_records), 10)
        for record in self.closure.derived_access_records:
            source = json.loads(record.source_access_payload)
            normalized = json.loads(record.normalized_access_payload)
            self.assertEqual(source["access_kind"], "read")
            self.assertEqual(normalized["access_kind"], "atomic")
            self.assertEqual(record.rule_id, "stageb.call.atomic-address-effect.v1")

    def test_request_partition_is_total_and_periodic_membership_is_nonempty(
        self,
    ) -> None:
        records = self.closure.request_records
        self.assertTrue(all(item.semantic_complete for item in records))
        self.assertEqual(
            sum(
                item.disposition is RequestSemanticDisposition.TARGET_SUPPORTED
                for item in records
            ),
            155,
        )
        self.assertEqual(
            sum(
                item.disposition
                is RequestSemanticDisposition.REVIEWED_MULTI_UNSUPPORTED
                for item in records
            ),
            10,
        )
        periodic = [
            item
            for item in records
            if item.request.request_scope.value == "periodic_dag"
        ]
        self.assertEqual(len(periodic), 2)
        self.assertEqual(
            len({item.request.subject_selector_key for item in periodic}), 2
        )
        self.assertTrue(all(item.guarded_call_key_digests for item in periodic))
        self.assertTrue(
            all(len(item.guarded_call_key_digests) == 58 for item in periodic)
        )
        for item in periodic:
            self.assertEqual(
                Counter(reason for _, reason in item.call_membership_reasons),
                Counter({"operation_consumer": 26, "standalone_region": 32}),
            )
        full_native = [
            item
            for item in records
            if item.request.request_scope.value == "full_native_kernel"
        ]
        self.assertTrue(
            all(
                reason == "full_native"
                for item in full_native
                for _, reason in item.call_membership_reasons
            )
        )

    def test_registry_and_projector_sources_are_frozen(self) -> None:
        self.assertEqual(
            self.closure.call_registry_snapshot_digest,
            DEFAULT_CALL_SEMANTIC_REGISTRY.snapshot_payload()["snapshot_digest"],
        )
        self.assertEqual(
            json.loads(self.closure.extern_boundary_catalog_payload),
            DEFAULT_CALL_SEMANTIC_REGISTRY.extern_boundary_catalog_payload(),
        )
        for relative_path, expected_digest in self.closure.producer_source_digests:
            self.assertEqual(
                byte_digest((ROOT / relative_path).read_bytes()),
                expected_digest,
                relative_path,
            )
        frozen_paths = {item[0] for item in self.closure.producer_source_digests}
        self.assertEqual(frozen_paths, set(required_stageb_producer_paths(ROOT)))
        for required in (
            "src/tilesight_for_tilelang/_tileops/entry_provider.py",
            "src/tilesight_for_tilelang/report_validation.py",
            "src/tilesight_for_tilelang/vnext_api.py",
            "src/tilesight_for_tilelang/vnext_schema.py",
            "tools/tileops_scan_pytest_plugin.py",
            "tools/build_tileops_latency_stageb_selection.py",
        ):
            self.assertIn(required, frozen_paths)

    def test_reviewed_match_catalog_exactly_covers_observed_contexts(self) -> None:
        projection = json.loads(self.closure.capture_projection_payload)
        observed: dict[str, set[str]] = {}
        for record in projection["records"]:
            for call in record["calls"]:
                payload = call["call_payload"]
                external = (
                    payload["callee_identity"]
                    if payload["callee_identity"] != payload["operator_identity"]
                    else None
                )
                matches = DEFAULT_CALL_SEMANTIC_REGISTRY.matches(
                    payload["operator_identity"], external, call["match_context"]
                )
                self.assertEqual(len(matches), 1)
                observed.setdefault(matches[0].surface_id, set()).add(
                    json.dumps(
                        call["match_context"],
                        sort_keys=True,
                        separators=(",", ":"),
                    )
                )
        self.assertEqual(
            {key: tuple(sorted(value)) for key, value in observed.items()},
            CALL_MATCH_CONTEXT_PAYLOADS,
        )

    def test_two_fresh_captures_are_distinct_but_project_identically(self) -> None:
        sources = self.stageb_envelope["source_artifacts"]
        self.assertNotEqual(
            sources["primary_capture_byte_digest"],
            sources["repeat_capture_byte_digest"],
        )
        self.assertEqual(
            self.closure.capture_projection_digest,
            content_digest(json.loads(self.closure.capture_projection_payload)),
        )

    def test_equal_preorder_branch_wrappers_use_distinct_descendant_intervals(
        self,
    ) -> None:
        regions = {
            "root": {
                "id": "root",
                "parent_id": None,
                "occurrence_ids": ["occ:body.preorder[0000]"],
            },
            "true": {
                "id": "true",
                "parent_id": "root",
                "occurrence_ids": ["occ:body.preorder[0010]"],
            },
            "false": {
                "id": "false",
                "parent_id": "root",
                "occurrence_ids": ["occ:body.preorder[0010]"],
            },
            "true.body": {
                "id": "true.body",
                "parent_id": "true",
                "occurrence_ids": ["occ:body.preorder[0011]"],
            },
            "false.body": {
                "id": "false.body",
                "parent_id": "false",
                "occurrence_ids": ["occ:body.preorder[0020]"],
            },
        }
        intervals = _source_region_intervals(regions)
        self.assertEqual(
            _call_source_region(
                {"occurrence_ids": ["occ:body.preorder[0015]"]}, intervals
            ),
            "true.body",
        )
        self.assertEqual(
            _call_source_region(
                {"occurrence_ids": ["occ:body.preorder[0025]"]}, intervals
            ),
            "false.body",
        )

    def test_equal_preorder_sibling_without_descendant_fails_closed(self) -> None:
        regions = {
            "root": {
                "id": "root",
                "parent_id": None,
                "occurrence_ids": ["occ:body.preorder[0000]"],
            },
            "left": {
                "id": "left",
                "parent_id": "root",
                "occurrence_ids": ["occ:body.preorder[0010]"],
            },
            "right": {
                "id": "right",
                "parent_id": "root",
                "occurrence_ids": ["occ:body.preorder[0010]"],
            },
            "left.body": {
                "id": "left.body",
                "parent_id": "left",
                "occurrence_ids": ["occ:body.preorder[0020]"],
            },
        }
        for occurrence in ("0015", "0025"):
            with self.subTest(occurrence=occurrence), self.assertRaisesRegex(
                ValueError, "equal-preorder siblings"
            ):
                _call_source_region(
                    {"occurrence_ids": [f"occ:body.preorder[{occurrence}]"]},
                    _source_region_intervals(regions),
                )

    def test_modified_or_added_producer_source_invalidates_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            shutil.copytree(
                ROOT / "src" / "tilesight_for_tilelang",
                root / "src" / "tilesight_for_tilelang",
            )
            (root / "tools").mkdir()
            for source in (ROOT / "tools").glob("*.py"):
                shutil.copy2(source, root / "tools" / source.name)
            schema = root / "src" / "tilesight_for_tilelang" / "vnext_schema.py"
            schema.write_text(schema.read_text(encoding="utf-8") + "\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "producer source digest"):
                stageb_closure_from_payload(
                    self.stageb_envelope["payload"],
                    stage0=self.stage0,
                    stagef=self.stagef,
                    expected_payload_digest=self.stageb_envelope["payload_digest"],
                    expected_capture_projection_digest=self.stageb_envelope[
                        "source_artifacts"
                    ]["contract_projection_digest"],
                    producer_root=root,
                )
            shutil.copy2(ROOT / "src" / "tilesight_for_tilelang" / "vnext_schema.py", schema)
            (root / "src" / "tilesight_for_tilelang" / "new_producer.py").write_text(
                "# newly added producer surface\n", encoding="utf-8"
            )
            with self.assertRaisesRegex(ValueError, "closure is incomplete or foreign"):
                stageb_closure_from_payload(
                    self.stageb_envelope["payload"],
                    stage0=self.stage0,
                    stagef=self.stagef,
                    expected_payload_digest=self.stageb_envelope["payload_digest"],
                    expected_capture_projection_digest=self.stageb_envelope[
                        "source_artifacts"
                    ]["contract_projection_digest"],
                    producer_root=root,
                )

    def test_capture_projection_binds_declared_upstream_universe(self) -> None:
        projection = json.loads(self.closure.capture_projection_payload)
        self.assertEqual(
            projection["source_stage0_payload_digest"],
            self.stage0_envelope["payload_digest"],
        )
        self.assertEqual(
            projection["source_stagef_payload_digest"],
            self.stagef_envelope["payload_digest"],
        )
        payload = dict(self.stageb_envelope["payload"])
        projection["source_stage0_payload_digest"] = "0" * 64
        payload["capture_projection_payload"] = json.dumps(
            projection, sort_keys=True, separators=(",", ":")
        )
        payload["capture_projection_digest"] = content_digest(projection)
        with self.assertRaisesRegex(ValueError, "another upstream universe"):
            stageb_closure_from_payload(
                payload,
                stage0=self.stage0,
                stagef=self.stagef,
                expected_payload_digest=content_digest(payload),
                expected_capture_projection_digest=content_digest(projection),
                producer_root=ROOT,
            )

    def test_shared_consumers_are_owned_by_their_lowest_common_region(self) -> None:
        regions = {
            "root": {"id": "root", "parent_id": None},
            "left": {"id": "left", "parent_id": "root"},
            "right": {"id": "right", "parent_id": "root"},
            "left.op": {"id": "left.op", "parent_id": "left"},
            "right.op": {"id": "right.op", "parent_id": "right"},
        }
        self.assertEqual(
            _lowest_common_region(("left.op", "right.op"), regions), "root"
        )

    def test_atomic_replacement_collisions_are_rejected(self) -> None:
        pairs = list(self.closure.superseded_access_occurrences)
        retained = self.closure.retained_access_occurrence_keys[0]
        pairs[0] = (pairs[0][0], retained)
        with self.assertRaisesRegex(ValueError, "replacements collide"):
            replace(self.closure, superseded_access_occurrences=tuple(pairs))
        pairs = list(self.closure.superseded_access_occurrences)
        pairs[1] = (pairs[1][0], pairs[0][1])
        with self.assertRaisesRegex(ValueError, "replacements collide"):
            replace(self.closure, superseded_access_occurrences=tuple(pairs))

    def test_decoder_binds_upstream_and_current_producer_sources(self) -> None:
        payload = dict(self.stageb_envelope["payload"])
        payload["source_stage0_payload_digest"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "source Stage-0"):
            stageb_closure_from_payload(
                payload,
                stage0=self.stage0,
                stagef=self.stagef,
                expected_payload_digest=content_digest(payload),
                expected_capture_projection_digest=self.stageb_envelope[
                    "source_artifacts"
                ]["contract_projection_digest"],
                producer_root=ROOT,
            )
        payload = dict(self.stageb_envelope["payload"])
        producer_rows = deepcopy(payload["producer_source_digests"])
        producer_rows[0][1] = "0" * 64
        payload["producer_source_digests"] = producer_rows
        with self.assertRaisesRegex(ValueError, "producer source digest"):
            stageb_closure_from_payload(
                payload,
                stage0=self.stage0,
                stagef=self.stagef,
                expected_payload_digest=content_digest(payload),
                expected_capture_projection_digest=self.stageb_envelope[
                    "source_artifacts"
                ]["contract_projection_digest"],
                producer_root=ROOT,
            )

    def test_decoder_rejects_coordinated_projection_identity_and_effect_mutation(
        self,
    ) -> None:
        for mutation in ("compiled", "effect"):
            with self.subTest(mutation=mutation):
                payload = dict(self.stageb_envelope["payload"])
                projection = json.loads(payload["capture_projection_payload"])
                if mutation == "compiled":
                    projection["records"][0]["compiled_kernel_digest"] = "0" * 64
                    expected_message = "compiled kernel identity"
                else:
                    call = next(
                        item
                        for record in projection["records"]
                        for item in record["calls"]
                        if item["call_payload"]["resolution"] == "exact"
                    )
                    call["call_payload"]["effect_set"] = ["pure_arithmetic"]
                    expected_message = "contradicts its descriptor"
                payload["capture_projection_payload"] = json.dumps(
                    projection, sort_keys=True, separators=(",", ":")
                )
                payload["capture_projection_digest"] = content_digest(projection)
                with self.assertRaisesRegex(ValueError, "trusted capture evidence"):
                    stageb_closure_from_payload(
                        payload,
                        stage0=self.stage0,
                        stagef=self.stagef,
                        expected_payload_digest=content_digest(payload),
                        expected_capture_projection_digest=self.stageb_envelope[
                            "source_artifacts"
                        ]["contract_projection_digest"],
                        producer_root=ROOT,
                    )
                with self.assertRaisesRegex(ValueError, expected_message):
                    stageb_closure_from_payload(
                        payload,
                        stage0=self.stage0,
                        stagef=self.stagef,
                        expected_payload_digest=content_digest(payload),
                        expected_capture_projection_digest=content_digest(projection),
                        producer_root=ROOT,
                    )


if __name__ == "__main__":
    unittest.main()
