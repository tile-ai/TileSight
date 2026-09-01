from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path

import pytest

from tools.tileops_scan_r0 import (
    BaselineContractError,
    baseline_row_id,
    build_baseline,
    compare_baselines,
    conservation_receipt,
    derived_child_lineage_id,
    publish_immutable,
    sha256_json,
    specialization_identity_record,
    stable_specialization_id,
    validate_baseline,
    validate_candidate_snapshot,
)

ROOT = Path(__file__).resolve().parents[1]
MANIFESTS = ROOT / "docs" / "manifests"


def _row() -> dict[str, object]:
    return {
        "observation_source": "official_pytest_dispatch",
        "source_file": "src/tileops/kernels/example.py",
        "source_line": 12,
        "kernel_class": "tileops.kernels.example.ExampleKernel",
        "workload_parameters": {"n": 128, "dtype": "float16"},
        "kernel_config": {"threads": 128},
    }


def _bind_child(before: dict, after: dict) -> None:
    after["payload"]["parent_payload_sha256"] = before["integrity"][
        "payload_sha256"
    ]
    after["integrity"]["payload_sha256"] = sha256_json(after["payload"])


def test_canonical_json_digest_is_mapping_order_independent() -> None:
    assert sha256_json({"b": 2, "a": [1, 3]}) == sha256_json(
        {"a": [1, 3], "b": 2}
    )


def test_legacy_capture_is_not_misrepresented_as_complete_identity() -> None:
    record = specialization_identity_record(_row(), tileops_revision="revision")
    assert record["status"] == "legacy_identity_incomplete"
    assert "tir_global_symbol" in record["missing_identity_fields"]
    assert record["identity_payload"]["tir_global_symbol"] is None
    assert record["capture_provenance"]["python_kernel_class"].endswith(
        "ExampleKernel"
    )


def test_raw_tvm_hash_is_not_part_of_provisional_identity() -> None:
    left = _row()
    right = deepcopy(left)
    left["tir_structural_hash"] = "free-object-process-a"
    right["tir_structural_hash"] = "free-object-process-b"
    left_payload = specialization_identity_record(left, tileops_revision="revision")
    right_payload = specialization_identity_record(right, tileops_revision="revision")
    left_id = baseline_row_id(left_payload)
    right_id = baseline_row_id(right_payload)
    assert left_id == right_id
    assert left_payload == right_payload
    assert left_id.startswith("tkl1:")


def test_selection_or_specialization_change_changes_identity() -> None:
    left = _row()
    right = deepcopy(left)
    right["kernel_config"]["threads"] = 256  # type: ignore[index]
    left_record = specialization_identity_record(left, tileops_revision="r")
    right_record = specialization_identity_record(right, tileops_revision="r")
    assert baseline_row_id(left_record) != baseline_row_id(right_record)


def test_complete_provider_evidence_produces_stable_specialization_id() -> None:
    row = _row()
    row.update(
        {
            "provider_id": "tileops.v1",
            "provider_version": "1",
            "source_surface_id": "surface.kernel.example.v1",
            "tir_global_symbol": "main",
            "construction_parameters": {"transpose_b": True},
            "runtime_selection_parameters": {"n": 128},
            "canonical_script_digest": "a" * 64,
        }
    )
    record = specialization_identity_record(row, tileops_revision="r")
    identity = stable_specialization_id(record)
    assert record["status"] == "complete"
    assert record["missing_identity_fields"] == []
    assert identity is not None and identity.startswith("tks1:")


def test_immutable_publication_replays_identical_and_rejects_overwrite(
    tmp_path: Path,
) -> None:
    path = tmp_path / "baseline.json"
    baseline = {"schema_version": "1.0", "payload": {}, "integrity": {}}
    assert publish_immutable(path, baseline) == "published"
    assert publish_immutable(path, baseline) == "already_present_identical"
    changed = deepcopy(baseline)
    changed["payload"] = {"changed": True}
    with pytest.raises(BaselineContractError, match="refusing to overwrite"):
        publish_immutable(path, changed)


def test_delta_is_layered_and_raw_artifact_change_does_not_change_identity() -> None:
    before = build_baseline(MANIFESTS)
    after = deepcopy(before)
    stable_id = before["payload"]["rows"][0]["baseline_row_id"]
    after["payload"]["rows"][0]["layer_snapshot"]["semantic"]["status"] = (
        "mutated_for_delta_test"
    )
    after["payload"]["rows"][0]["artifact_fingerprints"][
        "raw_tvm_structural_hash"
    ] = "b"
    _bind_child(before, after)
    delta = compare_baselines(before, after)
    assert delta["missing_specialization_ids"] == []
    assert delta["added_specialization_ids"] == []
    assert len(delta["layer_deltas"]) == 1
    assert delta["artifact_fingerprint_deltas"] == [
        {
            "baseline_row_id": stable_id,
            "before": before["payload"]["rows"][0]["artifact_fingerprints"],
            "after": after["payload"]["rows"][0]["artifact_fingerprints"],
            "identity_changed": False,
        }
    ]


def test_conservation_receipt_rejects_empty_complete_numeric_request() -> None:
    receipt = conservation_receipt(
        {
            "kernel_profiles": [
                {
                    "fixture_id": "bad",
                    "overall_status": "complete",
                    "numeric_requests": {
                        "overall_status": "complete",
                        "phase_cost_count": 0,
                    },
                    "readiness": {"reports": {"$map": []}},
                }
            ]
        }
    )
    assert receipt["status"] == "failed"
    assert any(item["status"] == "failed" for item in receipt["checks"])


def test_repository_scan_builds_valid_immutable_baseline() -> None:
    baseline = build_baseline(MANIFESTS)
    assert baseline["payload"]["row_count"] == 231
    assert baseline["payload"]["scan_policy"] == (
        "observation_only_no_production_hotfix"
    )
    assert baseline["payload"]["conservation_receipt"]["status"] == (
        "complete_for_represented_contracts"
    )
    assert baseline["payload"]["conservation_receipt"][
        "complete_numeric_profile_count"
    ] == 3
    assert validate_baseline(baseline, manifest_dir=MANIFESTS) == []


def test_baseline_digest_detects_mutation() -> None:
    baseline = build_baseline(MANIFESTS)
    mutated = json.loads(json.dumps(baseline))
    mutated["payload"]["rows"][0]["actual_support"] = "invented_complete"
    assert "baseline payload digest mismatch" in validate_baseline(mutated)


@pytest.mark.parametrize("mutation", ["source", "row", "identity"])
def test_recomputed_digest_cannot_bypass_frozen_closure(mutation: str) -> None:
    baseline = build_baseline(MANIFESTS)
    mutated = deepcopy(baseline)
    if mutation == "source":
        mutated["payload"]["source_manifests"].pop()
    elif mutation == "row":
        mutated["payload"]["rows"].pop()
        mutated["payload"]["row_count"] -= 1
    else:
        mutated["payload"]["rows"][0]["identity"]["capture_provenance"][
            "python_kernel_class"
        ] = "forged"
    mutated["integrity"]["payload_sha256"] = sha256_json(mutated["payload"])
    assert validate_baseline(mutated)


def test_actual_support_change_has_structured_metadata_delta() -> None:
    before = build_baseline(MANIFESTS)
    after = deepcopy(before)
    after["payload"]["rows"][0]["actual_support"] = "changed"
    _bind_child(before, after)
    delta = compare_baselines(before, after)
    assert delta["status"] == "changed"
    assert len(delta["row_metadata_deltas"]) == 1


def test_empty_numeric_profile_set_cannot_claim_represented_conservation() -> None:
    receipt = conservation_receipt({"kernel_profiles": []})
    assert receipt["status"] == "failed"
    assert receipt["full_conservation_status"] == "not_represented"


def test_validator_recomputes_identity_completeness() -> None:
    baseline = build_baseline(MANIFESTS)
    forged = deepcopy(baseline)
    identity = forged["payload"]["rows"][0]["identity"]
    identity["status"] = "complete"
    identity["missing_identity_fields"] = []
    forged["payload"]["rows"][0]["stable_specialization_id"] = (
        "tks1:" + "0" * 64
    )
    forged["integrity"]["payload_sha256"] = sha256_json(forged["payload"])
    errors = validate_baseline(forged)
    assert any("identity status is forged" in item for item in errors)


def test_candidate_snapshot_can_remove_lineage_and_delta_reports_it() -> None:
    before = build_baseline(MANIFESTS)
    after = deepcopy(before)
    removed = after["payload"]["rows"].pop(10)["baseline_row_id"]
    after["payload"]["row_count"] -= 1
    _bind_child(before, after)
    assert validate_candidate_snapshot(after) == []
    delta = compare_baselines(before, after)
    assert delta["missing_lineage_ids"] == [removed]


def test_lineage_survives_identity_promotion() -> None:
    before = build_baseline(MANIFESTS)
    after = deepcopy(before)
    row = after["payload"]["rows"][0]
    lineage = row["baseline_row_id"]
    payload = row["identity"]["identity_payload"]
    payload.update(
        {
            "provider_id": "tileops.v1",
            "provider_version": "1",
            "source_surface_id": "surface.v1",
            "tir_global_symbol": "main",
            "normalized_construction_parameters": {"transpose_b": True},
            "normalized_runtime_selection_parameters": {"fixture": "resolved"},
            "canonical_script_digest": "a" * 64,
        }
    )
    row["identity"]["status"] = "complete"
    row["identity"]["missing_identity_fields"] = []
    row["stable_specialization_id"] = stable_specialization_id(row["identity"])
    row["parent_baseline_row_ids"] = [lineage]
    after["payload"]["identity_promotions"] = [
        {
            "parent_baseline_row_ids": [lineage],
            "child_baseline_row_id": lineage,
            "stable_specialization_id": row["stable_specialization_id"],
        }
    ]
    assert row["baseline_row_id"] == lineage
    _bind_child(before, after)
    assert validate_candidate_snapshot(after) == []
    delta = compare_baselines(before, after)
    assert delta["missing_lineage_ids"] == []
    assert delta["identity_promotions"][0]["parent_baseline_row_ids"] == [lineage]
    assert delta["added_specialization_ids"] == [row["stable_specialization_id"]]


def test_scope_swap_fails_conservation() -> None:
    numeric = json.loads(
        (MANIFESTS / "tileops-five-kernel-observation-numeric-stage7.json").read_text(
            encoding="utf-8"
        )
    )
    profile = next(
        item
        for item in numeric["kernel_profiles"]
        if item["fixture_id"]
        == "gqa-prefill-b1-h32-hkv32-s2048-d128-fp16-causal"
    )
    request = profile["numeric_requests"][0]
    request["executable_scope"] = "full_native"
    request["periodic"] = []
    request["native"] = {"forged": True}
    receipt = conservation_receipt(numeric)
    assert receipt["status"] == "failed"
    scope_check = next(
        item
        for item in receipt["checks"]
        if item["invariant"].endswith(":numeric_scope_closed")
        and item["invariant"].startswith("gqa-")
    )
    assert scope_check["status"] == "failed"


@pytest.mark.parametrize("outcome_kind", ["periodic", "native"])
def test_incomplete_numeric_outcome_schema_fails_conservation(
    outcome_kind: str,
) -> None:
    numeric = json.loads(
        (MANIFESTS / "tileops-five-kernel-observation-numeric-stage7.json").read_text(
            encoding="utf-8"
        )
    )
    fixture = (
        "gqa-prefill-b1-h32-hkv32-s2048-d128-fp16-causal"
        if outcome_kind == "periodic"
        else "sum-m4096-n1024-fp16-last-dim"
    )
    profile = next(
        item for item in numeric["kernel_profiles"] if item["fixture_id"] == fixture
    )
    request = profile["numeric_requests"][0]
    if outcome_kind == "periodic":
        request["periodic"] = [
            {"region_id": item["region_id"]} for item in request["periodic"]
        ]
    else:
        request["native"] = {"forged": True}
    receipt = conservation_receipt(numeric)
    check = next(
        item
        for item in receipt["checks"]
        if item["invariant"] == f"{fixture}:numeric_scope_closed"
    )
    assert check["status"] == "failed"
    assert receipt["status"] == "failed"


def test_candidate_cannot_replace_frozen_check_set_with_invented_pass() -> None:
    candidate = build_baseline(MANIFESTS)
    candidate["payload"]["conservation_receipt"]["checks"] = [
        {"invariant": "invented", "status": "passed", "detail": "forged"}
    ]
    candidate["payload"]["conservation_receipt"]["status"] = (
        "complete_for_represented_contracts"
    )
    candidate["integrity"]["payload_sha256"] = sha256_json(candidate["payload"])
    errors = validate_candidate_snapshot(candidate)
    assert "conservation check set drops or duplicates frozen contracts" in errors


def test_promotion_table_must_be_canonical_child_projection() -> None:
    candidate = build_baseline(MANIFESTS)
    row = candidate["payload"]["rows"][1]
    payload = row["identity"]["identity_payload"]
    payload.update(
        {
            "provider_id": "tileops.v1",
            "provider_version": "1",
            "source_surface_id": "surface.v1",
            "tir_global_symbol": "main",
            "normalized_construction_parameters": {},
            "normalized_runtime_selection_parameters": {},
            "canonical_script_digest": "b" * 64,
        }
    )
    row["identity"]["status"] = "complete"
    row["identity"]["missing_identity_fields"] = []
    row["stable_specialization_id"] = stable_specialization_id(row["identity"])
    wrong_parent = candidate["payload"]["rows"][0]["baseline_row_id"]
    candidate["payload"]["identity_promotions"] = [
        {
            "parent_baseline_row_ids": [wrong_parent],
            "child_baseline_row_id": row["baseline_row_id"],
            "stable_specialization_id": row["stable_specialization_id"],
        }
    ]
    candidate["integrity"]["payload_sha256"] = sha256_json(candidate["payload"])
    errors = validate_candidate_snapshot(candidate)
    assert "identity promotions differ from child-row parent projection" in errors


def test_changed_candidate_requires_parent_payload_binding() -> None:
    before = build_baseline(MANIFESTS)
    after = deepcopy(before)
    after["payload"]["rows"][0]["actual_support"] = "changed"
    after["integrity"]["payload_sha256"] = sha256_json(after["payload"])
    with pytest.raises(BaselineContractError, match="not bound to the before"):
        compare_baselines(before, after)


def test_validator_requires_complete_frozen_conservation_check_set() -> None:
    baseline = build_baseline(MANIFESTS)
    forged = deepcopy(baseline)
    forged["payload"]["conservation_receipt"]["checks"] = [
        item
        for item in forged["payload"]["conservation_receipt"]["checks"]
        if item["status"] == "not_represented"
    ]
    forged["payload"]["conservation_receipt"]["status"] = (
        "complete_for_represented_contracts"
    )
    forged["integrity"]["payload_sha256"] = sha256_json(forged["payload"])
    errors = validate_baseline(forged)
    assert "conservation check set drops or duplicates frozen contracts" in errors
    assert "conservation check set differs from frozen contract" in errors
    assert "conservation receipt status does not match check statuses" in errors


def test_candidate_conservation_summary_must_close_over_fixture_checks() -> None:
    candidate = build_baseline(MANIFESTS)
    receipt = candidate["payload"]["conservation_receipt"]
    receipt["complete_numeric_profile_count"] = 0
    receipt["complete_numeric_fixture_ids"] = []
    candidate["integrity"]["payload_sha256"] = sha256_json(candidate["payload"])
    errors = validate_candidate_snapshot(candidate)
    assert "conservation complete numeric fixture set drops frozen fixtures" in errors
    assert (
        "conservation complete numeric fixture IDs do not close over fixture checks"
        in errors
    )


def test_candidate_cannot_claim_full_conservation_without_full_invariants() -> None:
    candidate = build_baseline(MANIFESTS)
    candidate["payload"]["conservation_receipt"][
        "full_conservation_status"
    ] = "complete"
    candidate["integrity"]["payload_sha256"] = sha256_json(candidate["payload"])
    errors = validate_candidate_snapshot(candidate)
    assert (
        "full conservation status does not match required invariant statuses" in errors
    )


def test_candidate_rejects_duplicate_stable_specialization_identity() -> None:
    candidate = build_baseline(MANIFESTS)
    first = candidate["payload"]["rows"][0]
    second = candidate["payload"]["rows"][1]
    for row in (first, second):
        identity_payload = row["identity"]["identity_payload"]
        identity_payload.update(
            {
                "provider_id": "tileops.v1",
                "provider_version": "1",
                "source_surface_id": "surface.shared.v1",
                "tir_global_symbol": "main",
                "normalized_construction_parameters": {},
                "normalized_runtime_selection_parameters": {},
                "canonical_script_digest": "c" * 64,
            }
        )
        row["identity"]["status"] = "complete"
        row["identity"]["missing_identity_fields"] = []
        row["stable_specialization_id"] = stable_specialization_id(row["identity"])
    second["identity"]["identity_payload"] = deepcopy(
        first["identity"]["identity_payload"]
    )
    second["stable_specialization_id"] = stable_specialization_id(second["identity"])
    candidate["integrity"]["payload_sha256"] = sha256_json(candidate["payload"])
    errors = validate_candidate_snapshot(candidate)
    assert "stable specialization IDs are duplicated across child rows" in errors


def test_compare_requires_promotion_when_existing_lineage_gains_stable_id() -> None:
    before = build_baseline(MANIFESTS)
    after = deepcopy(before)
    row = after["payload"]["rows"][0]
    identity_payload = row["identity"]["identity_payload"]
    identity_payload.update(
        {
            "provider_id": "tileops.v1",
            "provider_version": "1",
            "source_surface_id": "surface.v1",
            "tir_global_symbol": "main",
            "normalized_construction_parameters": {},
            "normalized_runtime_selection_parameters": {},
            "canonical_script_digest": "d" * 64,
        }
    )
    row["identity"]["status"] = "complete"
    row["identity"]["missing_identity_fields"] = []
    row["stable_specialization_id"] = stable_specialization_id(row["identity"])
    _bind_child(before, after)
    assert validate_candidate_snapshot(after) == []
    with pytest.raises(
        BaselineContractError,
        match="without a canonical identity promotion",
    ):
        compare_baselines(before, after)


def test_one_parent_can_split_into_multiple_stable_child_lineages() -> None:
    before = build_baseline(MANIFESTS)
    after = deepcopy(before)
    parent = after["payload"]["rows"].pop(0)
    parent_id = parent["baseline_row_id"]
    children = []
    for ordinal in (0, 1):
        child = deepcopy(parent)
        payload = child["identity"]["identity_payload"]
        payload.update(
            {
                "provider_id": "tileops.v1",
                "provider_version": "1",
                "source_surface_id": f"surface.child.{ordinal}.v1",
                "tir_global_symbol": f"child_{ordinal}",
                "normalized_construction_parameters": {},
                "normalized_runtime_selection_parameters": {},
                "canonical_script_digest": str(ordinal + 1) * 64,
            }
        )
        child["identity"]["status"] = "complete"
        child["identity"]["missing_identity_fields"] = []
        stable_id = stable_specialization_id(child["identity"])
        assert stable_id is not None
        child["stable_specialization_id"] = stable_id
        child["parent_baseline_row_ids"] = [parent_id]
        child["baseline_row_id"] = derived_child_lineage_id([parent_id], stable_id)
        children.append(child)
    after["payload"]["rows"] = [*children, *after["payload"]["rows"]]
    after["payload"]["row_count"] += 1
    after["payload"]["identity_promotions"] = [
        {
            "parent_baseline_row_ids": [parent_id],
            "child_baseline_row_id": child["baseline_row_id"],
            "stable_specialization_id": child["stable_specialization_id"],
        }
        for child in children
    ]
    _bind_child(before, after)
    assert validate_candidate_snapshot(after) == []
    delta = compare_baselines(before, after)
    assert delta["missing_lineage_ids"] == [parent_id]
    assert delta["added_lineage_ids"] == sorted(
        child["baseline_row_id"] for child in children
    )
    assert len(delta["identity_promotions"]) == 2


def test_candidate_can_add_source_evidence_without_dropping_frozen_sources() -> None:
    candidate = build_baseline(MANIFESTS)
    candidate["payload"]["source_manifests"].append(
        {"name": "r1-evidence.json", "sha256": "a" * 64, "size_bytes": 1}
    )
    candidate["integrity"]["payload_sha256"] = sha256_json(candidate["payload"])
    assert validate_candidate_snapshot(candidate) == []
    candidate["payload"]["source_manifests"].pop(0)
    candidate["integrity"]["payload_sha256"] = sha256_json(candidate["payload"])
    assert "candidate source manifest set drops frozen evidence" in (
        validate_candidate_snapshot(candidate)
    )
