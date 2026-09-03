from __future__ import annotations

import unittest
from dataclasses import replace
from types import SimpleNamespace

from tests.test_model_performance_report_contracts import _report
from tilesight_for_tilelang.diagnosis import (
    ModelDiagnosisPolicy,
    _cache,
    _fold_interval,
    _intersection_length,
    _union,
    diagnose_model_report,
)
from tilesight_for_tilelang.public_contracts import (
    CacheUtilizationFinding,
    EvidenceRecord,
    EvidenceReference,
    PeriodicRegionReport,
    RegionMembershipReport,
)


class ModelDiagnosisTest(unittest.TestCase):
    def _model(self):
        model = _report().model_performance
        assert model is not None
        return model

    def test_full_native_request_only_reports_applicable_categories(self):
        diagnosed = diagnose_model_report(self._model())
        self.assertEqual(len(diagnosed.diagnoses), 5)
        self.assertEqual(
            {item.kind for item in diagnosed.diagnoses},
            {
                "transfer_anomaly",
                "cache_utilization",
                "load_imbalance",
                "model_deviation",
            },
        )
        self.assertTrue(all(not item.observed_values for item in diagnosed.diagnoses))
        by_id = {item.diagnosis_id: item for item in diagnosed.diagnoses}
        self.assertEqual(by_id["diagnosis:request.native:cache"].status, "inconclusive")
        self.assertEqual(
            by_id["diagnosis:request.native:load_balance_cta"].status,
            "inconclusive",
        )
        self.assertEqual(
            by_id["diagnosis:request.native:model_deviation"].status,
            "not_evaluated",
        )
        self.assertEqual(
            by_id["diagnosis:request.native:load_balance_sm"].status,
            "not_detected",
        )

    def test_same_evidence_and_policy_produce_same_report(self):
        model = self._model()
        policy = ModelDiagnosisPolicy(overlap_ratio_threshold=0.2)
        left = diagnose_model_report(model, policy=policy)
        right = diagnose_model_report(model, policy=policy)
        self.assertEqual(left, right)
        self.assertEqual(left.model_evidence_digest, model.model_evidence_digest)
        self.assertNotEqual(left.report_digest, model.report_digest)

    def test_cache_unknown_is_not_reported_as_no_problem(self):
        request = SimpleNamespace(
            request_id="request.cache-unknown",
            memory=SimpleNamespace(
                used_for_latency=True,
                reason=None,
                assumptions=(),
                cache_findings=(
                    CacheUtilizationFinding(
                        evidence_digest=None,
                        access_name=None,
                        l2_hit_rate_threshold=0.5,
                        observed_l2_hit_rate=None,
                        l2_request_bytes=None,
                        outcome="insufficient_evidence",
                    ),
                ),
            ),
        )
        self.assertEqual(_cache(request).status, "inconclusive")

    def test_periodic_bounds_and_selected_schedule_are_kept_distinct(self):
        model = self._model()
        request = model.request_reports[0]
        schedule_ref = EvidenceReference(
            "tilesight.periodic_result",
            "request.native:region.loop",
            "e" * 64,
            "local",
        )
        periodic = PeriodicRegionReport(
            "region.loop",
            2.0e-6,
            2.0e-6,
            3.0e-6,
            2.0e-6,
            1.0e-6,
            0.5e-6,
            True,
            "model_exhaustive",
            4,
            (("phase.compute", 0.0),),
            (("tensor", ("phase.compute",)),),
            (schedule_ref,),
        )
        for bad_reference in (
            replace(schedule_ref, kind="calibration.profile"),
            replace(schedule_ref, locality="external"),
        ):
            with self.subTest(bad_reference=bad_reference), self.assertRaisesRegex(
                ValueError, "local TileSight result"
            ):
                replace(periodic, evidence_refs=(bad_reference,))
        graph = request.official_graph
        assert graph is not None
        phase = replace(request.phases[0], region_id="region.loop")
        graph = replace(
            graph,
            region_memberships=(
                RegionMembershipReport(
                    "region.loop",
                    "periodic_loop",
                    ("phase.compute",),
                    periodic_region_id="region.loop",
                ),
            ),
            result_artifact_digest=schedule_ref.digest,
        )
        request = replace(
            request,
            request_scope="periodic_dag",
            executable_scope="periodic",
            numeric_scope="periodic_ii",
            official_graph=graph,
            phases=(phase,),
            periodic_regions=(periodic,),
            whole_kernel=None,
        )
        model = type(model).create(
            schema_version=model.schema_version,
            status=model.status,
            request_reports=(request,),
            diagnoses=(),
            diagnosis_policy=model.diagnosis_policy,
            evidence_inventory=(
                *model.evidence_inventory,
                EvidenceRecord(
                    schedule_ref.kind,
                    schedule_ref.evidence_id,
                    schedule_ref.digest,
                    schedule_ref.locality,
                ),
            ),
            semantic_facts_digest=model.semantic_facts_digest,
        )
        diagnosed = diagnose_model_report(model)
        pipeline = next(
            item for item in diagnosed.diagnoses if item.kind == "pipeline_bottleneck"
        )
        self.assertEqual(pipeline.scope_id, "region.loop")
        values = {item.name: item.value for item in pipeline.modeled_values}
        self.assertEqual(values["resource_ii"], 2.0e-6)
        self.assertEqual(values["recurrence_ii"], 1.0e-6)
        self.assertIn(schedule_ref, pipeline.evidence_refs)
        by_id = {item.diagnosis_id: item for item in diagnosed.diagnoses}
        self.assertEqual(
            by_id["diagnosis:request.native:load_balance_sm"].status,
            "not_evaluated",
        )
        self.assertIn(
            "whole-kernel wave evidence is unavailable",
            by_id["diagnosis:request.native:load_balance_sm"].limitations,
        )

    def test_full_native_and_periodic_requests_route_diagnoses_by_scope(self):
        model = self._model()
        native = model.request_reports[0]
        assert native.official_graph is not None
        periodic = replace(
            native,
            request_id="request.periodic",
            request_scope="periodic_dag",
            executable_scope="none",
            numeric_scope=None,
            official_graph=replace(
                native.official_graph, request_id="request.periodic"
            ),
            whole_kernel=None,
            memory=replace(native.memory, request_id="request.periodic"),
        )
        model = type(model).create(
            schema_version=model.schema_version,
            status=model.status,
            request_reports=(native, periodic),
            diagnoses=(),
            diagnosis_policy=model.diagnosis_policy,
            evidence_inventory=model.evidence_inventory,
            semantic_facts_digest=model.semantic_facts_digest,
        )
        diagnosed = diagnose_model_report(model)
        by_id = {item.diagnosis_id: item for item in diagnosed.diagnoses}
        self.assertIn("diagnosis:request.native:load_balance_sm", by_id)
        self.assertNotIn("diagnosis:request.periodic:load_balance_sm", by_id)
        self.assertIn("diagnosis:request.native:model_deviation", by_id)
        self.assertNotIn("diagnosis:request.periodic:model_deviation", by_id)

    def test_wrapped_intervals_are_folded_and_deduplicated(self):
        intervals = _union(
            _fold_interval(8.0, 4.0, 10.0)
            + _fold_interval(0.0, 3.0, 10.0)
        )
        self.assertEqual(intervals, [(0.0, 3.0), (8.0, 10.0)])
        self.assertEqual(
            _intersection_length(intervals, [(1.0, 2.0), (9.0, 10.0)]),
            2.0,
        )


if __name__ == "__main__":
    unittest.main()
