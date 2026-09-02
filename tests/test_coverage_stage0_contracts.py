from __future__ import annotations

import json
import unittest
from copy import deepcopy
from dataclasses import asdict, replace
from pathlib import Path

from tilesight_for_tilelang.contracts import content_digest
from tilesight_for_tilelang.coverage_contracts import (
    CANONICAL_NATIVE_ROOT_POLICY_DIGEST,
    CANONICAL_NATIVE_ROOT_SELECTOR_KEY,
    DEFAULT_MODELING_INTENT,
    KERNEL_LATENCY_CONTRACT,
    PERIODIC_WITNESS_CONTRACT,
    CompiledKernelKey,
    EntryAttemptKey,
    EntryDisposition,
    EntryDispositionRecord,
    LaunchCardinalityRecord,
    LaunchDisposition,
    LaunchProjectionOwnerKind,
    LaunchProjectionRecord,
    LoweringRequestKey,
    RequestRole,
    RequestScope,
    RequestSubjectResolution,
    Stage0Baseline,
    Stage0EnvironmentIdentity,
    Stage0GeneratorIdentity,
    SubjectOccurrenceKind,
    SubjectOccurrenceRecord,
    SubjectResolutionStatus,
    SubjectSelectorKind,
    actual_subject_digest,
    periodic_selector_policy_digest,
    stage0_baseline_from_payload,
)
from tilesight_for_tilelang.coverage_stage0 import (
    _capture_identity_evidence,
    build_stage0_baseline,
    compiled_semantic_occurrence_key,
    project_repeated_block_binding_domains,
)

ROOT = Path(__file__).resolve().parents[1]
MANIFESTS = ROOT / "docs" / "manifests"


def _attempt(suffix: str = "a") -> EntryAttemptKey:
    return EntryAttemptKey(
        tileops_revision="1" * 40,
        entry_surface_id=f"TLPOPS.test.Kernel.{suffix}.V1",
        kernel_class=f"tileops.test.Kernel{suffix.upper()}",
        specialization_digest=content_digest({"suffix": suffix}),
    )


def _compiled(suffix: str = "a") -> CompiledKernelKey:
    return CompiledKernelKey(
        entry_attempt=_attempt(suffix),
        primfunc_symbol=f"kernel_{suffix}",
        primfunc_digest=content_digest({"tir": suffix}),
    )


def _product(kernel: CompiledKernelKey) -> LoweringRequestKey:
    return LoweringRequestKey.build(
        kernel=kernel,
        contract_id=KERNEL_LATENCY_CONTRACT.contract_id,
        contract_version=KERNEL_LATENCY_CONTRACT.version,
        subject_selector_key=CANONICAL_NATIVE_ROOT_SELECTOR_KEY,
        selector_policy_contract_digest=CANONICAL_NATIVE_ROOT_POLICY_DIGEST,
    )


def _environment() -> Stage0EnvironmentIdentity:
    return Stage0EnvironmentIdentity(
        tileops_revision="1" * 40,
        tilelang_version="0.1.12",
        tilelang_source_identity="sha256:" + "2" * 64,
        tilesight_revision="3" * 40,
        adapter_base_revision="4" * 40,
        adapter_base_tree_digest="5" * 64,
        source_file_digests=(("src/example.py", "6" * 64),),
        python_version="3.12.13",
        torch_version="2.10.0+cu129",
        cuda_toolkit_version="13.2",
        driver_version="595.71.05",
        gpu_arch="sm_90a",
        gpu_name="NVIDIA H200",
        locked_sm_clock_mhz=1500,
        locked_memory_clock_mhz=3201,
        capture_host_label="test-h200",
    )


def _generator() -> Stage0GeneratorIdentity:
    return Stage0GeneratorIdentity(
        adapter_base_revision="4" * 40,
        adapter_base_tree_digest="5" * 64,
        source_file_digests=(("tools/generator.py", "8" * 64),),
    )


def _baseline() -> Stage0Baseline:
    kernel = _compiled()
    product = _product(kernel)
    launch = LaunchCardinalityRecord(
        kernel=kernel,
        disposition=LaunchDisposition.SINGLE,
        launch_domain_ids=("launch.domain.0",),
        evidence_digest=content_digest({"domain": 0}),
    )
    subject_key = "region:root.0"
    subject_occurrence = SubjectOccurrenceRecord(
        kernel=kernel,
        kind=SubjectOccurrenceKind.NATIVE_REGION,
        subject_key=subject_key,
        region_id="root.0",
        descriptor_id=None,
        evidence_digest=content_digest(
            {
                "schema_version": "request-subject-occurrence/v1",
                "compiled_kernel_digest": kernel.digest,
                "kind": "native_region",
                "subject_key": subject_key,
                "region_id": "root.0",
                "descriptor_id": None,
            }
        ),
    )
    return Stage0Baseline(
        tileops_revision="1" * 40,
        environment=_environment(),
        generator_identity=_generator(),
        entry_provider_snapshot_digest="7" * 64,
        source_manifest_digests=(content_digest({"source": 1}),),
        entries=(
            EntryDispositionRecord(
                attempt=kernel.entry_attempt,
                disposition=EntryDisposition.CONCRETE_PRIMFUNC,
                adapter_attempted=True,
                compiled=kernel,
            ),
            EntryDispositionRecord(
                attempt=_attempt("b"),
                disposition=EntryDisposition.ENTRY_PROVIDER_UNAVAILABLE,
                adapter_attempted=False,
                compiled=None,
                diagnostic_code="TILEOPS_ENTRY_PROVIDER_UNAVAILABLE",
                diagnostic_boundary="tileops.entry_provider",
            ),
        ),
        requests=(product,),
        launches=(launch,),
        subject_resolutions=(
            RequestSubjectResolution(
                request=product,
                status=SubjectResolutionStatus.RESOLVED,
                actual_subject_keys=(subject_key,),
                occurrence_evidence_digests=(subject_occurrence.evidence_digest,),
                actual_subject_digests=(actual_subject_digest(product, subject_key),),
                evidence_digest=content_digest(
                    {
                        "schema_version": "request-subject-resolution-evidence/v1",
                        "request_digest": product.digest,
                        "status": "resolved",
                        "actual_subject_keys": [subject_key],
                        "occurrence_evidence_digests": [
                            subject_occurrence.evidence_digest
                        ],
                    }
                ),
            ),
        ),
        subject_occurrences=(subject_occurrence,),
        semantic_occurrence_owners=(),
        launch_projections=(
            LaunchProjectionRecord(
                owner_kind=LaunchProjectionOwnerKind.REQUEST,
                owner_digest=product.digest,
                kernel=kernel,
                disposition=LaunchDisposition.SINGLE,
                launch_evidence_digest=launch.evidence_digest,
            ),
        ),
    )


class CoverageStage0ContractTests(unittest.TestCase):
    def test_repeated_block_binding_projector_is_order_sensitive(self) -> None:
        axes = [
            {"ordinal": 0, "binding_tag": "blockIdx.x", "extent": "8"},
            {"ordinal": 1, "binding_tag": "blockIdx.y", "extent": "4"},
            {"ordinal": 2, "binding_tag": "blockIdx.x", "extent": "2"},
        ]
        self.assertEqual(
            project_repeated_block_binding_domains(axes),
            [axes[:2], axes[2:]],
        )

    def test_round_trip_revalidates_identity_and_conservation(self) -> None:
        baseline = _baseline()
        decoded = stage0_baseline_from_payload(baseline.to_payload())
        self.assertEqual(decoded, baseline)
        self.assertEqual(decoded.payload_digest, baseline.payload_digest)
        self.assertEqual(
            baseline.to_payload()["counts"]["entry_dispositions"],
            {
                "concrete_primfunc": 1,
                "entry_provider_unavailable": 1,
                "adapter_entry_failed": 0,
                "external_lowering_failed": 0,
            },
        )

    def test_request_contract_rejects_crossed_role_scope_and_selector(self) -> None:
        product = _product(_compiled())
        with self.assertRaisesRegex(ValueError, "role/scope/selector-kind"):
            LoweringRequestKey(
                kernel=product.kernel,
                request_contract_id=product.request_contract_id,
                request_contract_version=product.request_contract_version,
                request_role=RequestRole.KERNEL_LATENCY,
                request_scope=RequestScope.PERIODIC_DAG,
                subject_selector_kind=SubjectSelectorKind.CANONICAL_NATIVE_ROOT,
                subject_selector_key=product.subject_selector_key,
                selector_policy_contract_digest=product.selector_policy_contract_digest,
                modeling_intent_digest=DEFAULT_MODELING_INTENT.digest,
            )

    def test_request_codec_rejects_tampered_registry(self) -> None:
        payload = _baseline().to_payload()
        payload["requests"][0]["contract_registry_digest"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "foreign contract registry"):
            stage0_baseline_from_payload(payload)

    def test_codec_rejects_pre_hardening_schema(self) -> None:
        payload = _baseline().to_payload()
        payload["schema_version"] = "tileops-latency-stage0-baseline/v1"
        with self.assertRaisesRegex(ValueError, "unsupported Stage-0 baseline schema"):
            stage0_baseline_from_payload(payload)

    def test_request_codec_rejects_tampered_selector_and_intent(self) -> None:
        payload = _baseline().to_payload()
        payload["requests"][0]["subject_selector_key"] = "selector-policy:foreign"
        with self.assertRaisesRegex(ValueError, "canonical root selector"):
            stage0_baseline_from_payload(payload)
        payload = _baseline().to_payload()
        payload["requests"][0]["modeling_intent_digest"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "foreign modeling intent"):
            stage0_baseline_from_payload(payload)

    def test_subject_codec_rejects_a_digest_not_derived_from_its_key(self) -> None:
        payload = _baseline().to_payload()
        payload["subject_resolutions"][0]["actual_subject_digests"] = ["0" * 64]
        with self.assertRaisesRegex(ValueError, "canonical keys"):
            stage0_baseline_from_payload(payload)

    def test_periodic_request_cannot_invent_an_occurrence(self) -> None:
        envelope = json.loads(
            (MANIFESTS / "tileops-latency-stage0-baseline.json").read_text(
                encoding="utf-8"
            )
        )
        baseline = stage0_baseline_from_payload(envelope["payload"])
        original = next(
            item
            for item in baseline.requests
            if item.request_role is RequestRole.PERIODIC_WITNESS
        )
        invented_key = "periodic:invented-descriptor:invented-region"
        invented = LoweringRequestKey.build(
            kernel=original.kernel,
            contract_id=PERIODIC_WITNESS_CONTRACT.contract_id,
            contract_version=PERIODIC_WITNESS_CONTRACT.version,
            subject_selector_key=invented_key,
            selector_policy_contract_digest=periodic_selector_policy_digest(
                original.kernel, invented_key
            ),
        )
        payload = baseline.to_payload()
        payload["requests"] = [
            asdict(invented)
            if item["subject_selector_key"] == original.subject_selector_key
            else item
            for item in payload["requests"]
        ]
        resolution = next(
            item
            for item in payload["subject_resolutions"]
            if item["request"]["subject_selector_key"] == original.subject_selector_key
        )
        resolution["request"] = asdict(invented)
        resolution["actual_subject_keys"] = [invented_key]
        resolution["occurrence_evidence_digests"] = ["0" * 64]
        resolution["actual_subject_digests"] = [
            actual_subject_digest(invented, invented_key)
        ]
        resolution["evidence_digest"] = content_digest(
            {
                "schema_version": "request-subject-resolution-evidence/v1",
                "request_digest": invented.digest,
                "status": "resolved",
                "actual_subject_keys": [invented_key],
                "occurrence_evidence_digests": ["0" * 64],
            }
        )
        projection = next(
            item
            for item in payload["launch_projections"]
            if item["owner_digest"] == original.digest
        )
        projection["owner_digest"] = invented.digest
        with self.assertRaisesRegex(
            ValueError, "unknown occurrence|occurrence evidence"
        ):
            stage0_baseline_from_payload(payload)

    def test_semantic_launch_projection_cannot_cross_kernel(self) -> None:
        envelope = json.loads(
            (MANIFESTS / "tileops-latency-stage0-baseline.json").read_text(
                encoding="utf-8"
            )
        )
        payload = deepcopy(envelope["payload"])
        projection = next(
            item
            for item in payload["launch_projections"]
            if item["owner_kind"] == "call_occurrence"
        )
        original_kernel = projection["kernel"]
        replacement_launch = next(
            item for item in payload["launches"] if item["kernel"] != original_kernel
        )
        projection["kernel"] = replacement_launch["kernel"]
        projection["disposition"] = replacement_launch["disposition"]
        projection["launch_evidence_digest"] = replacement_launch["evidence_digest"]
        with self.assertRaisesRegex(ValueError, "another kernel"):
            stage0_baseline_from_payload(payload)

    def test_environment_rejects_a_foreign_gpu_target(self) -> None:
        payload = _baseline().to_payload()
        payload["environment"].update(
            {
                "gpu_name": "Foreign GPU",
                "gpu_arch": "sm_80",
                "locked_sm_clock_mhz": 1,
                "locked_memory_clock_mhz": 1,
            }
        )
        with self.assertRaisesRegex(ValueError, "locked NVIDIA H200"):
            stage0_baseline_from_payload(payload)

    def test_calibration_gpu_state_evidence_survives_clean_checkout(self) -> None:
        names = (
            "global_fragment_stream-64x128.gpu-state-before.csv",
            "global_fragment_stream-64x128.gpu-state-after.csv",
        )
        ignore_text = (ROOT / ".gitignore").read_text(encoding="utf-8")
        artifact_root = ROOT / "artifacts" / "h200-work-calibration-20260901"
        for name in names:
            self.assertTrue((artifact_root / name).is_file())
            self.assertIn(
                f"!artifacts/h200-work-calibration-20260901/{name}", ignore_text
            )

    def test_entry_dispositions_enforce_boundary_and_attempted_state(self) -> None:
        with self.assertRaisesRegex(ValueError, "adapter-owned boundary"):
            EntryDispositionRecord(
                attempt=_attempt(),
                disposition=EntryDisposition.ADAPTER_ENTRY_FAILED,
                adapter_attempted=True,
                compiled=None,
                diagnostic_code="ARTIFACT_INVALID",
                diagnostic_boundary="tilelang.compile",
            )
        with self.assertRaisesRegex(ValueError, "precede adapter"):
            EntryDispositionRecord(
                attempt=_attempt(),
                disposition=EntryDisposition.ENTRY_PROVIDER_UNAVAILABLE,
                adapter_attempted=True,
                compiled=None,
            )

    def test_launch_partition_rejects_unreviewed_multi(self) -> None:
        with self.assertRaisesRegex(ValueError, "reviewed multi-launch"):
            LaunchCardinalityRecord(
                kernel=_compiled(),
                disposition=LaunchDisposition.REVIEWED_MULTI_UNSUPPORTED,
                launch_domain_ids=("x", "y"),
                evidence_digest=content_digest(["x", "y"]),
            )

    def test_failed_launch_cannot_claim_domains(self) -> None:
        with self.assertRaisesRegex(ValueError, "unresolved/failed"):
            LaunchCardinalityRecord(
                kernel=_compiled(),
                disposition=LaunchDisposition.FAILED,
                launch_domain_ids=("foreign",),
                evidence_digest=content_digest(["foreign"]),
            )

    def test_baseline_rejects_missing_or_stale_launch_projection(self) -> None:
        baseline = _baseline()
        with self.assertRaisesRegex(ValueError, "launch projection ledger"):
            replace(baseline, launch_projections=())
        stale = replace(
            baseline.launch_projections[0],
            launch_evidence_digest="0" * 64,
        )
        with self.assertRaisesRegex(ValueError, "compiled launch evidence"):
            replace(baseline, launch_projections=(stale,))

    def test_baseline_rejects_missing_product_obligation(self) -> None:
        baseline = _baseline()
        with self.assertRaisesRegex(ValueError, "kernel-latency obligation"):
            replace(
                baseline,
                requests=(),
                subject_resolutions=(),
                subject_occurrences=(),
                launch_projections=(),
            )

    def test_baseline_rejects_launch_conservation_gap(self) -> None:
        baseline = _baseline()
        with self.assertRaisesRegex(ValueError, "launch four-way partition"):
            replace(baseline, launches=())

    def test_derived_counts_are_not_trusted_on_decode(self) -> None:
        payload = deepcopy(_baseline().to_payload())
        payload["counts"]["attempts"] = 99
        with self.assertRaisesRegex(ValueError, "derived counts"):
            stage0_baseline_from_payload(payload)

    def test_occurrence_identity_ignores_process_local_semantic_stable_id(self) -> None:
        kernel = _compiled()
        left = {
            "id": "access:0007",
            "stable_id": "vnext.access:process-a",
            "occurrence_ids": ["occ:body.preorder[0042]"],
        }
        right = {
            **left,
            "stable_id": "vnext.access:process-b",
        }
        self.assertEqual(
            compiled_semantic_occurrence_key(kernel, "access", left),
            compiled_semantic_occurrence_key(kernel, "access", right),
        )
        right["occurrence_ids"] = ["occ:body.preorder[0043]"]
        self.assertNotEqual(
            compiled_semantic_occurrence_key(kernel, "access", left),
            compiled_semantic_occurrence_key(kernel, "access", right),
        )

    def test_published_fresh_baseline_is_decodable_and_repeatable(self) -> None:
        envelope = json.loads(
            (MANIFESTS / "tileops-latency-stage0-baseline.json").read_text(
                encoding="utf-8"
            )
        )
        baseline = stage0_baseline_from_payload(envelope["payload"])
        self.assertEqual(envelope["payload_digest"], baseline.payload_digest)
        captures = envelope["source_artifacts"]["fresh_captures"]
        self.assertEqual(len(captures), 2)
        self.assertEqual(
            captures[0]["identity_projection_digest"],
            captures[1]["identity_projection_digest"],
        )
        self.assertNotEqual(captures[0]["byte_digest"], captures[1]["byte_digest"])
        counts = envelope["payload"]["counts"]
        self.assertEqual(counts["attempts"], 191)
        self.assertEqual(counts["compiled_kernels"], 154)
        self.assertEqual(counts["requests"], 156)
        self.assertEqual(
            counts["launch_dispositions"]["reviewed_multi_unsupported"], 10
        )
        self.assertEqual(counts["subject_occurrences"], 38)
        self.assertEqual(counts["semantic_occurrence_owners"], 6781)
        failed_entries = [
            item
            for item in baseline.entries
            if item.disposition is EntryDisposition.ADAPTER_ENTRY_FAILED
        ]
        unavailable_entries = [
            item
            for item in baseline.entries
            if item.disposition is EntryDisposition.ENTRY_PROVIDER_UNAVAILABLE
        ]
        self.assertTrue(
            all(
                item.attempt.entry_surface_id.startswith("tke1:")
                for item in failed_entries
            )
        )
        self.assertTrue(
            all(
                item.attempt.entry_surface_id.startswith("tlg1:")
                for item in unavailable_entries
            )
        )
        self.assertEqual(len(baseline.generator_identity.source_file_digests), 4)

    def test_frozen_tileops_inventory_projects_all_identity_partitions(self) -> None:
        capture = json.loads(
            (
                MANIFESTS / "tileops-kernel-ir-only-profile-observation-stage7.json"
            ).read_text(encoding="utf-8")
        )
        entry_capture = json.loads(
            (MANIFESTS / "tileops-entry-provider-observation-r1.json").read_text(
                encoding="utf-8"
            )
        )
        numeric = json.loads(
            (MANIFESTS / "tileops-full-numeric-generic-r6-summary.json").read_text(
                encoding="utf-8"
            )
        )
        calibration = json.loads(
            (MANIFESTS / "tileops-global-fragment-calibration-summary.json").read_text(
                encoding="utf-8"
            )
        )
        environment = json.loads(
            (MANIFESTS / "tileops-latency-stage0-environment.json").read_text(
                encoding="utf-8"
            )
        )
        generator = json.loads(
            (MANIFESTS / "tileops-latency-stage0-generator.json").read_text(
                encoding="utf-8"
            )
        )
        capture["stage0_environment_identity_digest"] = content_digest(environment)
        candidates = {}
        for record in entry_capture["records"]:
            values = record["resolution"]["candidates"]
            if values:
                candidates[record["kernel_class"]] = values
        multi = set(
            numeric["diagnostic_groups"]["DAG_MULTIPLE_LAUNCH_DOMAINS_UNSUPPORTED"][
                "kernel_classes"
            ]
        )
        hard_by_class = {
            item["kernel_class"]: item
            for item in numeric["hard_failures"]
            if item["code"] == "ARTIFACT_INVALID"
        }
        review_rows = []
        for profile in capture["profile_observations"]:
            if profile["disposition"] == "builder_unavailable":
                profile["entry_materialization"] = {
                    "status": "entry_provider_unavailable",
                    "diagnostic_code": "TILEOPS_ENTRY_PROVIDER_UNAVAILABLE",
                    "diagnostic_boundary": "tileops.entry_provider",
                }
                continue
            entry_failed = any(
                stage["stage"] == "entry" and stage["status"] == "failed"
                for stage in profile["stages"]
            )
            if entry_failed:
                profile["entry_materialization"] = {
                    "status": "adapter_entry_failed",
                    "diagnostic_code": "ARTIFACT_INVALID",
                    "diagnostic_boundary": "adapter.kernel.materialize",
                }
                continue
            specialization = profile.get(
                "entry_specialization", profile.get("kernel_config", {})
            )
            matching_candidates = [
                item
                for item in candidates[profile["kernel_class"]]
                if item["builder_kwargs"] == specialization
            ]
            self.assertEqual(len(matching_candidates), 1)
            candidate = matching_candidates[0]
            identity = candidate["identity_payload"]
            axis_count = 4 if profile["kernel_class"] in multi else 1
            axes = [
                {
                    "ordinal": index,
                    "binding_tag": f"blockIdx.{index % 3}",
                    "extent": "1",
                }
                for index in range(axis_count)
            ]
            domains = [axes] if axis_count == 1 else [axes[:3], axes[3:]]
            profile["entry_materialization"] = {
                "status": "concrete_primfunc",
                "primfunc_symbol": identity["tir_global_symbol"],
                "primfunc_digest": identity["canonical_script_digest"],
                "tir_launch_evidence": {
                    "status": "complete",
                    "block_axes": axes,
                    "launch_domains": domains,
                    "canonical_grid_rank": 3,
                    "topology_kind": (
                        "review_candidate_multi"
                        if axis_count > 3
                        else "single_candidate"
                    ),
                },
            }
            if axis_count > 3:
                attempt = EntryAttemptKey(
                    tileops_revision=numeric["tileops_revision"],
                    entry_surface_id=candidate["entry_id"],
                    kernel_class=profile["kernel_class"],
                    specialization_digest=content_digest(specialization),
                )
                compiled = CompiledKernelKey(
                    entry_attempt=attempt,
                    primfunc_symbol=identity["tir_global_symbol"],
                    primfunc_digest=identity["canonical_script_digest"],
                )
                review_rows.append(
                    {
                        "kernel_class": profile["kernel_class"],
                        "disposition": "reviewed_multi_unsupported",
                        "compiled_kernel_digest": compiled.digest,
                        "primfunc_digest": compiled.primfunc_digest,
                        "launch_signature_digest": content_digest(
                            {"block_axes": axes, "launch_domains": domains}
                        ),
                    }
                )
            profile["stage0_semantic_universe"] = {
                "status": "complete",
                "calls": [],
                "accesses": [],
                "periodic_descriptors": [],
            }
            profile["semantic_access_audit"] = {
                "status": "complete",
                "operations": [],
            }
            hard = hard_by_class.get(profile["kernel_class"])
            if hard is not None and hard["stage"] == "semantic":
                profile["stages"] = [
                    {
                        "stage": "semantic",
                        "status": "failed",
                        "diagnostics": [
                            {
                                "boundary": "adapter.semantic_analysis",
                                "code": hard["code"],
                                "message": hard["message"],
                                "details": {
                                    "exception_type": hard["exception_type"],
                                    "exception_message": hard["exception_message"],
                                },
                            }
                        ],
                    }
                ]
        baseline = build_stage0_baseline(
            capture=capture,
            numeric_summary=numeric,
            calibration_summary=calibration,
            launch_review={
                "schema_version": "tileops-launch-cardinality-review/v1",
                "tileops_revision": numeric["tileops_revision"],
                "review_status": "accepted",
                "projector_id": "tilelang.tirx.repeated-block-binding-domain.v1",
                "source_capture_identity_digest": content_digest(
                    _capture_identity_evidence(capture)
                ),
                "reviewed_candidates": review_rows,
            },
            environment_manifest=environment,
            generator_manifest=generator,
            entry_provider_catalog=entry_capture,
            tileops_revision=numeric["tileops_revision"],
        )
        counts = baseline.to_payload()["counts"]
        self.assertEqual(counts["attempts"], 191)
        self.assertEqual(counts["compiled_kernels"], 154)
        self.assertEqual(
            counts["entry_dispositions"],
            {
                "concrete_primfunc": 153,
                "entry_provider_unavailable": 28,
                "adapter_entry_failed": 9,
                "external_lowering_failed": 1,
            },
        )
        self.assertEqual(counts["launch_dispositions"]["single"], 149)
        self.assertEqual(counts["launch_dispositions"]["reviewed_multi_unsupported"], 5)
        self.assertEqual(counts["adapter_hard_failures"], 13)
        self.assertEqual(counts["cost_closed_result_conflicts"], 19)


if __name__ == "__main__":
    unittest.main()
