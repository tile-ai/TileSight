from __future__ import annotations

import json
import unittest
from dataclasses import asdict, replace

from tilesight_for_tilelang.contracts import content_digest
from tilesight_for_tilelang.contracts.cache.legacy import legacy_cache_evidence_payload
from tilesight_for_tilelang.lowering.cache import (
    AccessCacheEvidence,
    CacheModelAssumptionSnapshot,
    CacheTraversalSnapshot,
    MemoryHierarchyEvidence,
    MemoryTrafficEvidence,
)
from tilesight_for_tilelang.models import StageResult
from tilesight_for_tilelang.public_contracts import (
    AdapterProfileReport,
    CacheAccessReport,
    CacheHierarchyReport,
    CacheModelAssumptions,
    CacheTraversalProvenance,
    CacheUtilizationFinding,
    MemoryTrafficReport,
    NumericRequestResult,
    RequestMemoryAnalysis,
    SharedMemoryPhaseReport,
)
from tilesight_for_tilelang.report_validation import (
    require_valid_report,
    require_valid_report_payload,
)


def _traffic(*, dirty_attribution: bool = True) -> MemoryTrafficReport:
    return MemoryTrafficReport(
        payload_read_bytes=64.0,
        payload_write_bytes=0.0,
        l1_5_request_bytes=64.0,
        l2_request_bytes=48.0,
        ddr_read_bytes=32.0,
        ddr_write_bytes=0.0,
        rfo_bytes=0.0,
        dirty_created_bytes=0.0 if dirty_attribution else None,
        dirty_eviction_writeback_bytes=0.0 if dirty_attribution else None,
        dirty_terminal_flush_bytes=0.0 if dirty_attribution else None,
        dirty_resident_bytes=0.0 if dirty_attribution else None,
        transaction_amplification_bytes=0.0,
    )


def _usable_analysis() -> RequestMemoryAnalysis:
    access = CacheAccessReport(
        access_name="load.A",
        semantic_access_ids=("access:A",),
        resolved_phase_id="phase.load",
        semantic_placement="inner",
        tilesight_placement="inner",
        modeled_occurrence_scope="representative_inner_iteration",
        request_count=16.0,
        l1_5_hit_rate=0.25,
        l2_served_rate=0.375,
        l2_hit_rate_of_l1_5_misses=0.5,
        ddr_miss_rate=0.375,
        traffic=_traffic(dirty_attribution=False),
    )
    model = CacheModelAssumptions(
        "cache-ir-v2-tile-units",
        "tile_reuse_distance",
        "tile_allocation",
        128.0,
        "minimum_enabled_allocation",
        8,
        128,
        (("l2_associativity", "fixture"),),
    )
    internal_evidence = MemoryHierarchyEvidence(
        schema_version="memory-hierarchy-evidence/v1",
        request_digest="b" * 64,
        cache_problem_digest="c" * 64,
        tilesight_revision="tilesight:test",
        status="complete",
        per_access=(
            AccessCacheEvidence(
                cache_access_name="load.A",
                semantic_access_ids=("access:A",),
                phase_id="phase.load",
                semantic_placement="inner",
                tilesight_placement="inner",
                modeled_occurrence_scope="representative_inner_iteration",
                request_count=16.0,
                l1_5_hit_rate=0.25,
                l2_served_rate=0.375,
                l2_hit_rate_of_l1_5_misses=0.5,
                ddr_miss_rate=0.375,
                payload_read_bytes=64.0,
                payload_write_bytes=0.0,
                l1_5_request_bytes=64.0,
                l2_request_bytes=48.0,
                ddr_read_bytes=32.0,
                ddr_write_bytes=0.0,
                rfo_bytes=0.0,
                transaction_amplification_bytes=0.0,
            ),
        ),
        aggregate_l1_5_hit_rate=0.25,
        aggregate_l2_hit_rate_of_l1_5_misses=0.5,
        aggregate_ddr_miss_rate=0.375,
        total_traffic=MemoryTrafficEvidence(
            payload_read_bytes=64.0,
            l1_5_request_bytes=64.0,
            l2_request_bytes=48.0,
            ddr_read_bytes=32.0,
        ),
        model_assumptions=CacheModelAssumptionSnapshot(
            "cache-ir-v2-tile-units",
            "tile_reuse_distance",
            "tile_allocation",
            128.0,
            "minimum_enabled_allocation",
            8,
            128,
            (("l2_associativity", "fixture"),),
        ),
        assumptions=(),
        diagnostics=(),
        traversal_provenance=CacheTraversalSnapshot(
            "row_major",
            "semantic_default_launch_order",
            132,
            wave_size=132,
        ),
    )
    evidence_digest = content_digest(legacy_cache_evidence_payload(internal_evidence))
    hierarchy = CacheHierarchyReport(
        evidence_digest=evidence_digest,
        schema_version="memory-hierarchy-evidence/v1",
        request_digest="b" * 64,
        cache_problem_digest="c" * 64,
        tilesight_revision="tilesight:test",
        status="complete",
        aggregate_l1_5_hit_rate=0.25,
        aggregate_l2_hit_rate_of_l1_5_misses=0.5,
        aggregate_ddr_miss_rate=0.375,
        traffic=_traffic(),
        accesses=(access,),
        model_assumptions=model,
        traversal_provenance=CacheTraversalProvenance(
            "row_major",
            "semantic_default_launch_order",
            132,
            wave_size=132,
        ),
    )
    return RequestMemoryAnalysis(
        "periodic.primary",
        "cache_complete",
        True,
        (hierarchy,),
        (("phase.load", "tilesight.load"),),
        (
            CacheUtilizationFinding(
                evidence_digest, None, 0.6, 0.5, 48.0, "predicted_issue"
            ),
            CacheUtilizationFinding(
                evidence_digest, "load.A", 0.6, 0.5, 48.0, "predicted_issue"
            ),
        ),
        (),
        32768,
        32768,
        0,
        232448,
        "compiled",
        7,
    )


class MemoryAnalysisContractTest(unittest.TestCase):
    def test_frozen_v1_evidence_digest_and_formatted_report_round_trip(self):
        # Independently reproduced from HEAD 95d0ab3's original v1 projection.
        hierarchy = _usable_analysis().hierarchy[0]
        self.assertEqual(
            hierarchy.evidence_digest,
            "204f5a110df2efd7863430148ec6c0349980d1acbf3d001d545969cf5be4f5af",
        )
        payload = self._valid_payload()
        for newline in ("\n", "\r\n"):
            with self.subTest(newline=repr(newline)):
                decoded = json.loads(json.dumps(payload, indent=2).replace("\n", newline))
                self.assertEqual(require_valid_report_payload(decoded), payload)

    def test_v1_rejects_coordinate_bindings_and_unknown_schema(self):
        for bindings in ([], [["axis.0", "block.x"]]):
            with self.subTest(bindings=bindings):
                payload = self._valid_payload()
                hierarchy = payload["numeric_results"][0]["memory_analysis"]["hierarchy"][0]
                hierarchy["traversal_provenance"]["coordinate_bindings"] = bindings
                with self.assertRaisesRegex(Exception, "coordinate_bindings"):
                    require_valid_report_payload(payload)
        with self.assertRaisesRegex(ValueError, "unsupported legacy"):
            replace(_usable_analysis().hierarchy[0], schema_version="unknown")

    def test_current_coordinate_identity_is_not_projected_silently_to_v1(self):
        traversal = CacheTraversalSnapshot(
            "row_major", "semantic_default_launch_order", 132, wave_size=132,
            coordinate_bindings=(("axis.0", "block.x"),),
        )
        self.assertEqual(asdict(traversal)["coordinate_bindings"], (("axis.0", "block.x"),))
        self.assertNotEqual(
            content_digest(traversal),
            content_digest(replace(traversal, coordinate_bindings=(("axis.0", "block.y"),))),
        )
        # Public v1 only represents the shared base, not internal coordinates.
        with self.assertRaises((TypeError, ValueError)):
            replace(_usable_analysis().hierarchy[0], traversal_provenance=traversal)

    def test_public_report_round_trips_complete_cache_evidence(self):
        numeric = NumericRequestResult(
            "periodic.primary",
            "periodic_dag",
            None,
            "partial",
            "none",
            "fixture",
            memory_analysis=_usable_analysis(),
        )
        report = AdapterProfileReport(
            None,
            None,
            None,
            None,
            numeric_results=(numeric,),
            stages=(StageResult("model", "partial"),),
        )
        payload = require_valid_report(report)
        self.assertEqual(
            payload["numeric_results"][0]["memory_analysis"]["status"],
            "cache_complete",
        )

    def test_fallback_cannot_claim_it_changed_latency(self):
        with self.assertRaisesRegex(ValueError, "latency ownership"):
            RequestMemoryAnalysis(
                request_id="periodic.primary",
                status="cache_fallback",
                used_for_latency=True,
                hierarchy=(),
                phase_bindings=(),
                cache_findings=(),
                shared_memory_phases=(),
                semantic_shared_bytes_per_cta=None,
                compiled_static_smem_bytes_per_cta=None,
                compiled_dynamic_smem_bytes_per_cta=None,
                capacity_bytes_per_sm=None,
                smem_allocation_basis="unknown",
                smem_only_resident_ctas_per_sm_limit=None,
                reason_code="CACHE_PROJECTION_INSUFFICIENT_EVIDENCE",
                reason="fixture",
            )

    def test_payload_validator_rejects_fabricated_fallback_hierarchy(self):
        numeric = NumericRequestResult(
            "periodic.primary",
            "periodic_dag",
            None,
            "partial",
            "none",
            "fixture",
            memory_analysis=_usable_analysis(),
        )
        report = AdapterProfileReport(
            None,
            None,
            None,
            None,
            numeric_results=(numeric,),
            stages=(StageResult("model", "partial"),),
        )
        payload = require_valid_report(report)
        memory = payload["numeric_results"][0]["memory_analysis"]
        memory["status"] = "cache_fallback"
        memory["used_for_latency"] = False
        memory["reason_code"] = "CACHE_PROJECTION_INSUFFICIENT_EVIDENCE"
        memory["reason"] = "fixture"
        with self.assertRaisesRegex(Exception, "fallback/failure"):
            require_valid_report_payload(payload)

    def test_threshold_is_audit_data_not_hidden_policy(self):
        analysis = _usable_analysis()
        finding = analysis.cache_findings[0]
        self.assertEqual(finding.l2_hit_rate_threshold, 0.6)
        self.assertEqual(finding.outcome, "predicted_issue")
        changed = replace(
            finding,
            l2_hit_rate_threshold=0.4,
            outcome="not_detected",
        )
        self.assertEqual(changed.observed_l2_hit_rate, finding.observed_l2_hit_rate)

    def test_payload_validator_rejects_out_of_range_nested_hit_rate(self):
        payload = self._valid_payload()
        memory = payload["numeric_results"][0]["memory_analysis"]
        memory["hierarchy"][0]["accesses"][0]["l1_5_hit_rate"] = 9.0
        with self.assertRaisesRegex(Exception, "l1_5_hit_rate"):
            require_valid_report_payload(payload)

    def test_payload_validator_rejects_stale_cache_evidence_digest(self):
        payload = self._valid_payload()
        hierarchy = payload["numeric_results"][0]["memory_analysis"]["hierarchy"][0]
        hierarchy["aggregate_l1_5_hit_rate"] = 0.3
        with self.assertRaisesRegex(Exception, "evidence digest"):
            require_valid_report_payload(payload)

    def test_public_cache_evidence_preserves_schema_placements_and_unknown_dirty(self):
        payload = self._valid_payload()
        hierarchy = payload["numeric_results"][0]["memory_analysis"]["hierarchy"][0]
        access = hierarchy["accesses"][0]
        self.assertEqual(hierarchy["schema_version"], "memory-hierarchy-evidence/v1")
        self.assertEqual(access["semantic_placement"], "inner")
        self.assertEqual(access["tilesight_placement"], "inner")
        self.assertIsNone(access["traffic"]["dirty_created_bytes"])
        self.assertEqual(hierarchy["traffic"]["dirty_created_bytes"], 0.0)

    def test_payload_validator_rejects_invented_phase_binding(self):
        payload = self._valid_payload()
        memory = payload["numeric_results"][0]["memory_analysis"]
        memory["phase_bindings"].append(["invented", "tilesight.invented"])
        with self.assertRaisesRegex(Exception, "phase bindings"):
            require_valid_report_payload(payload)

    def test_payload_validator_rejects_missing_cache_finding(self):
        payload = self._valid_payload()
        memory = payload["numeric_results"][0]["memory_analysis"]
        memory["cache_findings"].pop()
        with self.assertRaisesRegex(Exception, "findings"):
            require_valid_report_payload(payload)

    def test_allocation_basis_rejects_unknown_as_none(self):
        with self.assertRaisesRegex(ValueError, "zero proof"):
            replace(
                _usable_analysis(),
                semantic_shared_bytes_per_cta=0,
                compiled_static_smem_bytes_per_cta=0,
                compiled_dynamic_smem_bytes_per_cta=None,
                smem_allocation_basis="none",
                smem_only_resident_ctas_per_sm_limit=None,
            )

    def test_allocation_basis_keeps_positive_partial_compiled_unknown(self):
        result = replace(
            _usable_analysis(),
            semantic_shared_bytes_per_cta=0,
            compiled_static_smem_bytes_per_cta=None,
            compiled_dynamic_smem_bytes_per_cta=4096,
            smem_allocation_basis="unknown",
            smem_only_resident_ctas_per_sm_limit=None,
        )
        self.assertEqual(result.smem_allocation_basis, "unknown")

    def test_positive_shared_traffic_requires_service_cost(self):
        with self.assertRaisesRegex(ValueError, "requires measured service"):
            SharedMemoryPhaseReport(
                "tilesight.load",
                ("operation.load",),
                128.0,
                0.0,
                0.0,
                0.0,
                False,
                "d" * 64,
            )

    @staticmethod
    def _valid_payload():
        numeric = NumericRequestResult(
            "periodic.primary",
            "periodic_dag",
            None,
            "partial",
            "none",
            "fixture",
            memory_analysis=_usable_analysis(),
        )
        report = AdapterProfileReport(
            None,
            None,
            None,
            None,
            numeric_results=(numeric,),
            stages=(StageResult("model", "partial"),),
        )
        return require_valid_report(report)


if __name__ == "__main__":
    unittest.main()
