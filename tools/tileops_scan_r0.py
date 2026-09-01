"""Stage-R0 contracts for immutable TileOps scan baselines.

This module deliberately has no TileLang, TileOps, CUDA, or TileSight import.  It
operates on already captured observation manifests.  Capture and remediation are
therefore separate activities: a scanner can publish evidence, while this module
can only identify, freeze, compare, and validate that evidence.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

SCHEMA_VERSION = "1.0"
IDENTITY_SCHEMA = "tileops.concrete_kernel_specialization.v1"
BASELINE_KIND = "tileops_observation_only_scan_baseline"
FROZEN_ROW_COUNT = 231
FROZEN_TILEOPS_REVISION = "95ba6cae78856ec2f610535fde3d44df198d39e8"
EXPECTED_COMPLETE_NUMERIC_FIXTURES = frozenset(
    {
        "gqa-prefill-b1-h32-hkv32-s2048-d128-fp16-causal",
        "sum-m4096-n1024-fp16-last-dim",
        "conv2d-b1-ic128-ih64-iw64-oc256-k1-fp16",
    }
)
REQUIRED_LEGACY_CONSERVATION_INVARIANTS = frozenset(
    {
        "operation_to_action_coverage",
        "action_fragment_service_owner",
        "proof_to_edge_projection",
        "buffer_access_to_service_owner",
        "multiplicity_single_owner",
    }
)
REQUIRED_COMPLETE_IDENTITY_FIELDS = (
    "provider_id",
    "provider_version",
    "source_surface_id",
    "tir_global_symbol",
    "normalized_construction_parameters",
    "normalized_runtime_selection_parameters",
    "canonical_script_digest",
)


def _expected_conservation_check_ids() -> frozenset[str]:
    per_fixture = {
        f"{fixture}:{suffix}"
        for fixture in EXPECTED_COMPLETE_NUMERIC_FIXTURES
        for suffix in (
            "request_report_bijection",
            "legacy_request_phase_cost_closure",
            "numeric_scope_closed",
        )
    }
    return frozenset(
        {
            "frozen_complete_numeric_fixture_set",
            *REQUIRED_LEGACY_CONSERVATION_INVARIANTS,
            *per_fixture,
        }
    )

SOURCE_MANIFESTS = (
    "tileops-kernel-static-inventory-stage7.json",
    "tileops-kernel-construction-inventory-stage7.json",
    "tileops-all-smoke-dispatch-observation-stage7.json",
    "tileops-kernel-dispatch-reconciliation-stage7.json",
    "tileops-kernel-ir-only-profile-observation-stage7.json",
    "tileops-five-kernel-observation-numeric-stage7.json",
    "tileops-kernel-cupti-comparisons-stage7.json",
    "tileops-kernel-specialization-matrix-stage7.json",
)


class BaselineContractError(ValueError):
    """Raised when immutable scan evidence violates the R0 contract."""


def _canonical_value(value: Any) -> Any:
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise BaselineContractError("non-finite JSON number in scan evidence")
        return value
    if isinstance(value, Mapping):
        if any(not isinstance(key, str) for key in value):
            raise BaselineContractError("scan evidence mappings require string keys")
        return {key: _canonical_value(value[key]) for key in sorted(value)}
    if isinstance(value, (list, tuple)):
        return [_canonical_value(item) for item in value]
    raise BaselineContractError(
        f"scan evidence contains unsupported value {type(value).__name__}"
    )


def canonical_json_bytes(value: Any) -> bytes:
    """Return the one canonical JSON encoding used by R0 digests."""

    normalized = _canonical_value(value)
    return json.dumps(
        normalized,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")


def sha256_json(value: Any) -> str:
    return hashlib.sha256(canonical_json_bytes(value)).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _is_sha256(value: Any) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    )


def _finite_nonnegative_number(value: Any) -> bool:
    return (
        not isinstance(value, bool)
        and isinstance(value, (int, float))
        and math.isfinite(float(value))
        and value >= 0
    )


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def specialization_identity_record(
    row: Mapping[str, Any], *, tileops_revision: str
) -> dict[str, Any]:
    """Describe identity evidence without upgrading legacy capture metadata.

    Stage-7 observations predate the private provider contract.  Capture source is
    therefore kept as provenance, never fabricated into provider identity.  The
    Python kernel class is likewise not a TIR global symbol.  Until R1 supplies all
    required fields these records are explicitly incomplete.
    """

    capture_provenance = {
        "observation_source": row.get("observation_source"),
        "fixture_id": row.get("fixture_id"),
        "python_kernel_class": row.get("kernel_class"),
        "path": row.get("source_file"),
        "line": row.get("source_line"),
        "legacy_observed_workload_parameters": row.get("workload_parameters") or {},
    }
    identity_payload = {
        "identity_schema": IDENTITY_SCHEMA,
        "tileops_revision": tileops_revision,
        "provider_id": row.get("provider_id"),
        "provider_version": row.get("provider_version"),
        "source_surface_id": row.get("source_surface_id"),
        "tir_global_symbol": row.get("tir_global_symbol"),
        "normalized_construction_parameters": row.get("construction_parameters"),
        "normalized_runtime_selection_parameters": row.get(
            "runtime_selection_parameters"
        ),
        "specialization_kwargs": row.get("kernel_config") or {},
        "canonical_script_digest": row.get("canonical_script_digest"),
    }
    missing = _missing_or_invalid_identity_fields(identity_payload)
    return _canonical_value(
        {
            "status": "complete" if not missing else "legacy_identity_incomplete",
            "missing_identity_fields": missing,
            "identity_payload": identity_payload,
            "capture_provenance": capture_provenance,
        }
    )


def _missing_or_invalid_identity_fields(
    identity_payload: Mapping[str, Any],
) -> tuple[str, ...]:
    missing: list[str] = []
    for field in REQUIRED_COMPLETE_IDENTITY_FIELDS:
        value = identity_payload.get(field)
        if field in {
            "normalized_construction_parameters",
            "normalized_runtime_selection_parameters",
        }:
            valid = isinstance(value, Mapping)
        elif field == "canonical_script_digest":
            valid = _is_sha256(value)
        else:
            valid = isinstance(value, str) and bool(value)
        if not valid:
            missing.append(field)
    return tuple(missing)


def baseline_row_id(identity_record: Mapping[str, Any]) -> str:
    """Return permanent lineage identity, independent of matrix row position."""

    lineage_payload = {
        "kind": "legacy_stage7_baseline_lineage",
        "tileops_revision": identity_record.get("identity_payload", {}).get(
            "tileops_revision"
        ),
        "capture_provenance": identity_record.get("capture_provenance"),
        "legacy_specialization_kwargs": identity_record.get(
            "identity_payload", {}
        ).get("specialization_kwargs"),
    }
    return f"tkl1:{sha256_json(lineage_payload)}"


def stable_specialization_id(identity_record: Mapping[str, Any]) -> str | None:
    if identity_record.get("status") != "complete":
        return None
    return f"tks1:{sha256_json(identity_record['identity_payload'])}"


def derived_child_lineage_id(
    parent_baseline_row_ids: Iterable[str], stable_id: str
) -> str:
    """Return a deterministic lineage for one child created by a proved split."""

    parents = sorted(set(parent_baseline_row_ids))
    if not parents or not stable_id:
        raise BaselineContractError(
            "derived child lineage requires parent lineage and stable identity"
        )
    return "tkl1:" + sha256_json(
        {
            "kind": "resolved_split_child_lineage",
            "parent_baseline_row_ids": parents,
            "stable_specialization_id": stable_id,
        }
    )


def _canonical_identity_promotions(
    rows: Iterable[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Project the one authoritative child-row parent relation."""

    projected: list[dict[str, Any]] = []
    for row in rows:
        parents = row.get("parent_baseline_row_ids")
        stable_id = row.get("stable_specialization_id")
        if not parents:
            continue
        if not stable_id:
            # Parent lineage without a resolved child identity is not a promotion.
            continue
        projected.append(
            {
                "parent_baseline_row_ids": sorted(set(parents)),
                "child_baseline_row_id": row.get("baseline_row_id"),
                "stable_specialization_id": stable_id,
            }
        )
    return sorted(
        projected,
        key=lambda item: (
            item["parent_baseline_row_ids"],
            item["child_baseline_row_id"],
            item["stable_specialization_id"],
        ),
    )


def _stage_map(observation: Mapping[str, Any] | None) -> dict[str, str]:
    if not observation:
        return {}
    result: dict[str, str] = {}
    for item in observation.get("stages") or ():
        if isinstance(item, Mapping) and item.get("stage") and item.get("status"):
            result[str(item["stage"])] = str(item["status"])
    return result


def _diagnostic_codes(observation: Mapping[str, Any] | None) -> list[str]:
    if not observation:
        return []
    codes: set[str] = set()
    for item in observation.get("stages") or ():
        for diagnostic in item.get("diagnostics") or ():
            code = diagnostic.get("code")
            if code:
                codes.add(str(code))
    return sorted(codes)


def _layer_snapshot(
    row: Mapping[str, Any], observation: Mapping[str, Any] | None
) -> dict[str, Any]:
    stages = _stage_map(observation)
    actual = row.get("actual_support")
    entry_status = "observed"
    if actual == "entry_unavailable":
        entry_status = "unavailable"
    elif actual == "not_evaluated":
        entry_status = "not_evaluated"
    return {
        "entry": {
            "status": entry_status,
            "disposition": None if observation is None else observation.get("disposition"),
        },
        "semantic": {"status": stages.get("semantic", "not_represented")},
        "operation_facts": {"status": "not_represented_in_stage7_schema"},
        "schedule": {"status": "not_separately_represented"},
        "work": {"status": "not_separately_represented"},
        "legacy_aggregate_readiness": {
            "status": stages.get("readiness", "not_represented")
        },
        "request": {"status": stages.get("request", "not_represented")},
        "numeric": {
            "status": (
                "complete" if row.get("model_estimate_s") is not None else "not_run"
            ),
            "bound_type": row.get("bound_type"),
            "model_estimate_s": row.get("model_estimate_s"),
            "measurement": row.get("measurement"),
            "relative_error": row.get("relative_error"),
        },
        "diagnostic_codes": sorted(
            set(row.get("diagnostic_codes") or ()) | set(_diagnostic_codes(observation))
        ),
    }


def _observation_indexes(
    profiles: Mapping[str, Any], numeric: Mapping[str, Any]
) -> tuple[dict[str, Mapping[str, Any]], dict[str, Mapping[str, Any]], dict[str, Mapping[str, Any]]]:
    by_test: dict[str, Mapping[str, Any]] = {}
    by_kernel: dict[str, Mapping[str, Any]] = {}
    for item in profiles.get("profile_observations") or ():
        test_id = item.get("test_id")
        kernel = item.get("kernel_class")
        if test_id:
            by_test[str(test_id)] = item
        if kernel:
            by_kernel[str(kernel)] = item
    by_fixture = {
        str(item["fixture_id"]): item
        for item in numeric.get("kernel_profiles") or ()
        if item.get("fixture_id")
    }
    return by_test, by_kernel, by_fixture


def _row_observation(
    row: Mapping[str, Any],
    *,
    by_test: Mapping[str, Mapping[str, Any]],
    by_kernel: Mapping[str, Mapping[str, Any]],
    by_fixture: Mapping[str, Mapping[str, Any]],
) -> Mapping[str, Any] | None:
    fixture = row.get("fixture_id")
    if fixture and fixture in by_fixture:
        return by_fixture[fixture]
    if fixture and fixture in by_test:
        return by_test[fixture]
    kernel = row.get("kernel_class")
    return by_kernel.get(kernel) if kernel else None


def _artifact_fingerprints(
    row: Mapping[str, Any], observation: Mapping[str, Any] | None
) -> dict[str, Any]:
    result: dict[str, Any] = {}
    observation = observation or {}
    raw_hash = observation.get("tir_structural_hash") or row.get("tir_structural_hash")
    if raw_hash is not None:
        result["raw_tvm_structural_hash"] = raw_hash
        result["raw_tvm_structural_hash_identity_authority"] = False
    specialization_digest = observation.get("specialization_digest")
    if specialization_digest is not None:
        result["observation_specialization_digest"] = specialization_digest
    for field in (
        "canonical_script_digest",
        "generated_cuda_digest",
        "binary_digest",
        "cubin_digest",
    ):
        value = observation.get(field, row.get(field))
        if value is not None:
            result[field] = value
    return result


@dataclass(frozen=True)
class ConservationCheck:
    invariant: str
    status: str
    detail: str

    def to_json(self) -> dict[str, str]:
        return {
            "invariant": self.invariant,
            "status": self.status,
            "detail": self.detail,
        }


def _readiness_reports(profile: Mapping[str, Any]) -> Iterable[Mapping[str, Any]]:
    readiness = profile.get("readiness")
    if not isinstance(readiness, Mapping):
        return ()
    reports = readiness.get("reports")
    if not isinstance(reports, Mapping):
        return ()
    pairs = reports.get("$map")
    if not isinstance(pairs, list):
        return ()
    return tuple(
        pair[1]
        for pair in pairs
        if isinstance(pair, list)
        and len(pair) == 2
        and isinstance(pair[1], Mapping)
    )


def conservation_receipt(numeric: Mapping[str, Any]) -> dict[str, Any]:
    """Validate what the Stage-7 serialized schema can actually prove.

    Action/access/multiplicity sets were not serialized in this historical
    baseline.  They are reported as ``not_represented`` rather than fabricated as
    passing.  New R4/R4B manifests must upgrade those checks to machine-proved.
    """

    checks: list[ConservationCheck] = []
    complete_profiles = [
        item
        for item in numeric.get("kernel_profiles") or ()
        if item.get("overall_status") == "complete"
    ]
    observed_complete_fixtures = {
        str(item.get("fixture_id")) for item in complete_profiles
    }
    checks.append(
        ConservationCheck(
            "frozen_complete_numeric_fixture_set",
            (
                "passed"
                if observed_complete_fixtures == EXPECTED_COMPLETE_NUMERIC_FIXTURES
                else "failed"
            ),
            (
                f"expected={sorted(EXPECTED_COMPLETE_NUMERIC_FIXTURES)!r}; "
                f"observed={sorted(observed_complete_fixtures)!r}"
            ),
        )
    )
    for profile in complete_profiles:
        fixture = str(profile.get("fixture_id"))
        raw_requests = profile.get("numeric_requests") or ()
        requests = (
            (raw_requests,)
            if isinstance(raw_requests, Mapping)
            else tuple(item for item in raw_requests if isinstance(item, Mapping))
        )
        request_by_id = {
            str(item["request_id"]): item
            for item in requests
            if item.get("request_id")
        }
        reports = tuple(_readiness_reports(profile))
        report_by_id = {
            str(item["request_id"]): item
            for item in reports
            if item.get("request_id")
        }
        request_ids_close = (
            bool(request_by_id)
            and set(request_by_id) == set(report_by_id)
            and len(request_by_id) == len(requests)
            and len(report_by_id) == len(reports)
        )
        checks.append(
            ConservationCheck(
                f"{fixture}:request_report_bijection",
                "passed" if request_ids_close else "failed",
                (
                    f"numeric_request_ids={sorted(request_by_id)!r}; "
                    f"readiness_request_ids={sorted(report_by_id)!r}"
                ),
            )
        )
        closure_details: list[dict[str, Any]] = []
        closure_passed = request_ids_close
        scope_details: list[dict[str, Any]] = []
        numeric_closed = request_ids_close
        for request_id, request in request_by_id.items():
            report = report_by_id.get(request_id, {})
            template = report.get("request_template") or {}
            closure = report.get("static_closure_receipt") or {}
            probe = report.get("probe_receipt") or {}
            selected_phase_ids = closure.get("selected_phase_ids") or ()
            component_coverage = closure.get("component_coverage") or ()
            component_phase_sequence = [
                item[0]
                for item in component_coverage
                if isinstance(item, list) and item and isinstance(item[0], str)
            ]
            component_phase_ids = set(component_phase_sequence)
            phase_cost_count = request.get("phase_cost_count")
            context_count = request.get("context_count")
            expected_cost_count = (
                len(selected_phase_ids) * context_count
                if isinstance(context_count, int)
                else None
            )
            item_passed = bool(selected_phase_ids) and all(
                (
                    report.get("readiness") == "complete_except_cost",
                    report.get("static_assembly_status") == "passed",
                    closure.get("$type") == "StaticClosureReceipt",
                    bool(closure.get("closure_digest")),
                    probe.get("status")
                    in {
                        "lower_periodic_passed_result_discarded",
                        "model_native_passed_result_discarded",
                    },
                    template.get("request_id") == request_id,
                    len(selected_phase_ids) == len(set(selected_phase_ids)),
                    len(component_phase_sequence) == len(component_phase_ids),
                    set(selected_phase_ids) == component_phase_ids,
                    isinstance(phase_cost_count, int) and phase_cost_count > 0,
                    phase_cost_count == expected_cost_count,
                )
            )
            closure_passed = closure_passed and item_passed
            closure_details.append(
                {
                    "request_id": request_id,
                    "selected_phase_count": len(selected_phase_ids),
                    "component_phase_count": len(component_phase_ids),
                    "context_count": context_count,
                    "phase_cost_count": phase_cost_count,
                    "expected_phase_cost_count": expected_cost_count,
                    "passed": item_passed,
                }
            )
            request_scope = request.get("request_scope")
            executable_scope = request.get("executable_scope")
            periodic = request.get("periodic") or ()
            native = request.get("native")
            selected_region_ids = report.get("selected_region_ids") or ()
            periodic_region_ids = [
                item.get("region_id")
                for item in periodic
                if isinstance(item, Mapping) and item.get("region_id")
            ]
            periodic_outcomes_valid = bool(periodic) and all(
                isinstance(item, Mapping)
                and item.get("search_complete") is True
                and item.get("endpoint_scope") == "model_exhaustive"
                and all(
                    _finite_nonnegative_number(item.get(field))
                    for field in (
                        "best_ii_s",
                        "selected_ii_s",
                        "worst_ii_s",
                        "credit_ii_s",
                        "recurrence_ii_s",
                        "resource_ii_s",
                    )
                )
                and item.get("best_ii_s")
                <= item.get("selected_ii_s")
                <= item.get("worst_ii_s")
                for item in periodic
            )
            native_outcome_valid = isinstance(native, Mapping) and all(
                (
                    _finite_nonnegative_number(native.get("total_s")),
                    _finite_nonnegative_number(native.get("kernel_body_s")),
                    _finite_nonnegative_number(native.get("per_work_unit_s")),
                    isinstance(native.get("waves"), int)
                    and not isinstance(native.get("waves"), bool)
                    and native.get("waves") > 0,
                    isinstance(native.get("resident_ctas_per_sm"), int)
                    and not isinstance(native.get("resident_ctas_per_sm"), bool)
                    and native.get("resident_ctas_per_sm") > 0,
                    isinstance(native.get("effective_resident_ctas_per_sm"), int)
                    and not isinstance(
                        native.get("effective_resident_ctas_per_sm"), bool
                    )
                    and native.get("effective_resident_ctas_per_sm") > 0,
                )
            )
            if request_scope == "periodic_dag":
                scope_passed = all(
                    (
                        executable_scope == "periodic",
                        bool(periodic_region_ids),
                        len(periodic_region_ids) == len(set(periodic_region_ids)),
                        set(periodic_region_ids) == set(selected_region_ids),
                        periodic_outcomes_valid,
                        native is None,
                    )
                )
            elif request_scope == "full_native":
                scope_passed = all(
                    (
                        executable_scope == "full_native",
                        not periodic,
                        native_outcome_valid,
                        template.get("root_region_id") in set(selected_region_ids),
                    )
                )
            else:
                scope_passed = False
            numeric_closed = numeric_closed and scope_passed and (
                request.get("overall_status") == "complete"
            )
            scope_details.append(
                {
                    "request_id": request_id,
                    "request_scope": request_scope,
                    "executable_scope": executable_scope,
                    "periodic_region_ids": periodic_region_ids,
                    "selected_region_ids": selected_region_ids,
                    "has_native": isinstance(native, Mapping) and bool(native),
                    "passed": scope_passed,
                }
            )
        checks.append(
            ConservationCheck(
                f"{fixture}:legacy_request_phase_cost_closure",
                "passed" if closure_passed else "failed",
                json.dumps(closure_details, sort_keys=True, separators=(",", ":")),
            )
        )
        checks.append(
            ConservationCheck(
                f"{fixture}:numeric_scope_closed",
                "passed" if numeric_closed else "failed",
                json.dumps(scope_details, sort_keys=True, separators=(",", ":")),
            )
        )
    for invariant in sorted(REQUIRED_LEGACY_CONSERVATION_INVARIANTS):
        checks.append(
            ConservationCheck(
                invariant,
                "not_represented",
                "Stage-7 baseline did not serialize the required fact sets; R4/R4B must upgrade this gate",
            )
        )
    failed = [item for item in checks if item.status == "failed"]
    return {
        "schema_version": "1.0",
        "status": "failed" if failed else "complete_for_represented_contracts",
        "full_conservation_status": "not_represented",
        "complete_numeric_profile_count": len(complete_profiles),
        "complete_numeric_fixture_ids": sorted(observed_complete_fixtures),
        "checks": [item.to_json() for item in checks],
    }


def build_baseline(manifest_dir: Path) -> dict[str, Any]:
    manifest_dir = manifest_dir.resolve()
    sources = {name: manifest_dir / name for name in SOURCE_MANIFESTS}
    missing = [name for name, path in sources.items() if not path.is_file()]
    if missing:
        raise BaselineContractError(f"missing source manifests: {missing}")

    matrix = load_json(sources["tileops-kernel-specialization-matrix-stage7.json"])
    profiles = load_json(
        sources["tileops-kernel-ir-only-profile-observation-stage7.json"]
    )
    numeric = load_json(sources["tileops-five-kernel-observation-numeric-stage7.json"])
    revision = matrix.get("tileops_revision")
    if not isinstance(revision, str) or not revision:
        raise BaselineContractError("matrix has no TileOps revision")
    if revision != FROZEN_TILEOPS_REVISION:
        raise BaselineContractError("matrix TileOps revision differs from frozen R0 evidence")
    if matrix.get("scan_policy") != "observation_only_no_production_hotfix":
        raise BaselineContractError("matrix lost observation-only scan policy")

    by_test, by_kernel, by_fixture = _observation_indexes(profiles, numeric)
    rows: list[dict[str, Any]] = []
    for source_index, row in enumerate(matrix.get("rows") or ()):  # source order is evidence
        observation = _row_observation(
            row,
            by_test=by_test,
            by_kernel=by_kernel,
            by_fixture=by_fixture,
        )
        identity = specialization_identity_record(row, tileops_revision=revision)
        row_id = baseline_row_id(identity)
        rows.append(
            {
                "baseline_row_id": row_id,
                "stable_specialization_id": stable_specialization_id(identity),
                "parent_baseline_row_ids": [],
                "identity": identity,
                "source_row_index": source_index,
                "fixture_id": row.get("fixture_id"),
                "kernel_class": row.get("kernel_class"),
                "actual_support": row.get("actual_support"),
                "row_metadata": {
                    "theoretical_support": row.get("theoretical_support"),
                    "actual_support": row.get("actual_support"),
                    "extern_disposition": row.get("extern_disposition"),
                    "observation_source": row.get("observation_source"),
                    "source_file": row.get("source_file"),
                    "source_line": row.get("source_line"),
                    "op_classes": row.get("op_classes") or [],
                },
                "layer_snapshot": _layer_snapshot(row, observation),
                "artifact_fingerprints": _artifact_fingerprints(row, observation),
            }
        )
    ids = [row["baseline_row_id"] for row in rows]
    if len(ids) != len(set(ids)):
        collisions = sorted({item for item in ids if ids.count(item) > 1})
        raise BaselineContractError(f"baseline row ID collision: {collisions}")

    source_records = [
        {
            "name": name,
            "sha256": sha256_file(path),
            "size_bytes": path.stat().st_size,
        }
        for name, path in sorted(sources.items())
    ]
    payload = {
        "kind": BASELINE_KIND,
        "tileops_revision": revision,
        "scan_policy": matrix["scan_policy"],
        "identity_schema": IDENTITY_SCHEMA,
        "parent_payload_sha256": None,
        "source_manifests": source_records,
        "row_count": len(rows),
        "rows": rows,
        "identity_promotions": _canonical_identity_promotions(rows),
        "conservation_receipt": conservation_receipt(numeric),
    }
    return {
        "schema_version": SCHEMA_VERSION,
        "payload": payload,
        "integrity": {
            "algorithm": "sha256",
            "payload_sha256": sha256_json(payload),
        },
    }


def _validate_snapshot(
    envelope: Mapping[str, Any],
    *,
    manifest_dir: Path | None,
    frozen_r0: bool,
) -> list[str]:
    errors: list[str] = []
    if envelope.get("schema_version") != SCHEMA_VERSION:
        errors.append("unsupported baseline schema")
    payload = envelope.get("payload")
    integrity = envelope.get("integrity")
    if not isinstance(payload, Mapping) or not isinstance(integrity, Mapping):
        return [*errors, "baseline requires payload and integrity mappings"]
    if integrity.get("algorithm") != "sha256":
        errors.append("baseline integrity algorithm must be sha256")
    if integrity.get("payload_sha256") != sha256_json(payload):
        errors.append("baseline payload digest mismatch")
    if payload.get("kind") != BASELINE_KIND:
        errors.append("baseline kind mismatch")
    if payload.get("identity_schema") != IDENTITY_SCHEMA:
        errors.append("baseline identity schema mismatch")
    if payload.get("tileops_revision") != FROZEN_TILEOPS_REVISION:
        errors.append("baseline TileOps revision mismatch")
    if payload.get("scan_policy") != "observation_only_no_production_hotfix":
        errors.append("baseline scan policy mismatch")
    parent_payload_sha256 = payload.get("parent_payload_sha256")
    if parent_payload_sha256 is not None and not _is_sha256(parent_payload_sha256):
        errors.append("parent payload digest is invalid")
    if frozen_r0 and parent_payload_sha256 is not None:
        errors.append("frozen root baseline cannot have a parent payload digest")
    source_records = payload.get("source_manifests")
    if not isinstance(source_records, list):
        errors.append("baseline source manifests must be a list")
        source_records = []
    source_names = [
        item.get("name") for item in source_records if isinstance(item, Mapping)
    ]
    if len(source_names) != len(set(source_names)):
        errors.append("baseline source manifest names are duplicated")
    if frozen_r0 and set(source_names) != set(SOURCE_MANIFESTS):
        errors.append("baseline source manifest set differs from frozen schema")
    if not frozen_r0 and not set(SOURCE_MANIFESTS) <= set(source_names):
        errors.append("candidate source manifest set drops frozen evidence")
    rows = payload.get("rows")
    if not isinstance(rows, list):
        errors.append("baseline rows must be a list")
        rows = []
    if payload.get("row_count") != len(rows):
        errors.append("baseline row count mismatch")
    if frozen_r0 and payload.get("row_count") != FROZEN_ROW_COUNT:
        errors.append("baseline frozen row denominator mismatch")
    ids = [item.get("baseline_row_id") for item in rows if isinstance(item, Mapping)]
    if len(ids) != len(set(ids)) or any(not item for item in ids):
        errors.append("baseline row IDs are missing or duplicated")
    stable_ids = [
        item.get("stable_specialization_id")
        for item in rows
        if isinstance(item, Mapping) and item.get("stable_specialization_id")
    ]
    if len(stable_ids) != len(set(stable_ids)):
        errors.append("stable specialization IDs are duplicated across child rows")
    for expected_index, row in enumerate(rows):
        if not isinstance(row, Mapping):
            errors.append(f"baseline row {expected_index} is not a mapping")
            continue
        if frozen_r0 and row.get("source_row_index") != expected_index:
            errors.append(f"baseline row {expected_index} source index mismatch")
        identity = row.get("identity")
        if not isinstance(identity, Mapping):
            errors.append(f"baseline row {expected_index} identity is missing")
            continue
        identity_payload = identity.get("identity_payload")
        if not isinstance(identity_payload, Mapping):
            errors.append(f"baseline row {expected_index} identity payload is missing")
            continue
        if identity_payload.get("identity_schema") != IDENTITY_SCHEMA:
            errors.append(f"baseline row {expected_index} identity schema mismatch")
        if identity_payload.get("tileops_revision") != payload.get("tileops_revision"):
            errors.append(f"baseline row {expected_index} identity revision mismatch")
        expected_missing = list(_missing_or_invalid_identity_fields(identity_payload))
        expected_status = (
            "complete" if not expected_missing else "legacy_identity_incomplete"
        )
        if identity.get("status") != expected_status:
            errors.append(f"baseline row {expected_index} identity status is forged")
        if identity.get("missing_identity_fields") != expected_missing:
            errors.append(f"baseline row {expected_index} missing identity fields drifted")
        capture = identity.get("capture_provenance")
        metadata = row.get("row_metadata")
        if not isinstance(capture, Mapping) or not isinstance(metadata, Mapping):
            errors.append(f"baseline row {expected_index} capture metadata is missing")
        else:
            if capture.get("fixture_id") != row.get("fixture_id"):
                errors.append(f"baseline row {expected_index} fixture provenance mismatch")
            if capture.get("python_kernel_class") != row.get("kernel_class"):
                errors.append(f"baseline row {expected_index} kernel provenance mismatch")
            if capture.get("observation_source") != metadata.get("observation_source"):
                errors.append(f"baseline row {expected_index} observation provenance mismatch")
            if capture.get("path") != metadata.get("source_file"):
                errors.append(f"baseline row {expected_index} source path provenance mismatch")
            if capture.get("line") != metadata.get("source_line"):
                errors.append(f"baseline row {expected_index} source line provenance mismatch")
        expected_id = baseline_row_id(identity)
        parents = row.get("parent_baseline_row_ids")
        observed_id = row.get("baseline_row_id")
        if observed_id != expected_id:
            expected_child_id = None
            if isinstance(parents, list) and parents and row.get(
                "stable_specialization_id"
            ):
                expected_child_id = derived_child_lineage_id(
                    parents, row["stable_specialization_id"]
                )
            is_in_place_promotion = (
                isinstance(parents, list)
                and observed_id in parents
                and bool(row.get("stable_specialization_id"))
            )
            if observed_id != expected_child_id and not is_in_place_promotion:
                errors.append(f"baseline row {expected_index} ID does not match identity")
        expected_stable = stable_specialization_id(identity)
        if row.get("stable_specialization_id") != expected_stable:
            errors.append(f"baseline row {expected_index} stable identity mismatch")
        if not isinstance(parents, list) or len(parents) != len(set(parents)):
            errors.append(f"baseline row {expected_index} parent lineage is invalid")
    promotions = payload.get("identity_promotions")
    if not isinstance(promotions, list):
        errors.append("identity promotions must be a list")
        promotions = []
    canonical_promotions = _canonical_identity_promotions(
        item for item in rows if isinstance(item, Mapping)
    )
    if promotions != canonical_promotions:
        errors.append("identity promotions differ from child-row parent projection")
    receipt = payload.get("conservation_receipt")
    if not isinstance(receipt, Mapping):
        errors.append("represented conservation contracts failed")
    elif receipt.get("schema_version") != "1.0":
        errors.append("conservation receipt schema mismatch")
    else:
        complete_fixture_ids = receipt.get("complete_numeric_fixture_ids")
        if not isinstance(complete_fixture_ids, list) or any(
            not isinstance(item, str) or not item for item in complete_fixture_ids
        ):
            errors.append("conservation complete numeric fixture IDs are invalid")
            complete_fixture_ids = []
        complete_fixture_id_set = set(complete_fixture_ids)
        if len(complete_fixture_ids) != len(complete_fixture_id_set):
            errors.append("conservation complete numeric fixture IDs are duplicated")
        if receipt.get("complete_numeric_profile_count") != len(
            complete_fixture_id_set
        ):
            errors.append("conservation complete numeric count mismatch")
        if not EXPECTED_COMPLETE_NUMERIC_FIXTURES <= complete_fixture_id_set:
            errors.append("conservation complete numeric fixture set drops frozen fixtures")
        if frozen_r0 and complete_fixture_id_set != set(
            EXPECTED_COMPLETE_NUMERIC_FIXTURES
        ):
            errors.append("conservation complete numeric fixture set mismatch")
        checks = receipt.get("checks")
        if not isinstance(checks, list):
            errors.append("conservation checks must be a list")
            checks = []
        check_ids = [
            item.get("invariant") for item in checks if isinstance(item, Mapping)
        ]
        if len(check_ids) != len(set(check_ids)) or not set(
            _expected_conservation_check_ids()
        ) <= set(check_ids):
            errors.append("conservation check set drops or duplicates frozen contracts")
        if frozen_r0 and set(check_ids) != set(_expected_conservation_check_ids()):
            errors.append("conservation check set differs from frozen contract")
        check_by_invariant = {
            item.get("invariant"): item
            for item in checks
            if isinstance(item, Mapping)
        }
        fixture_check_suffixes = (
            "request_report_bijection",
            "legacy_request_phase_cost_closure",
            "numeric_scope_closed",
        )
        fixture_ids_from_checks: set[str] = set()
        for check_id in check_ids:
            if not isinstance(check_id, str):
                continue
            for suffix in fixture_check_suffixes:
                marker = f":{suffix}"
                if check_id.endswith(marker):
                    fixture_ids_from_checks.add(check_id[: -len(marker)])
                    break
        if fixture_ids_from_checks != complete_fixture_id_set:
            errors.append(
                "conservation complete numeric fixture IDs do not close over fixture checks"
            )
        for fixture_id in complete_fixture_id_set:
            expected_fixture_checks = {
                f"{fixture_id}:{suffix}" for suffix in fixture_check_suffixes
            }
            if not expected_fixture_checks <= set(check_ids):
                errors.append(
                    f"conservation fixture {fixture_id} drops required checks"
                )
        if frozen_r0:
            for invariant in REQUIRED_LEGACY_CONSERVATION_INVARIANTS:
                if check_by_invariant.get(invariant, {}).get("status") != "not_represented":
                    errors.append(
                        f"legacy conservation invariant {invariant} must remain not_represented"
                    )
        full_statuses = [
            check_by_invariant.get(invariant, {}).get("status")
            for invariant in REQUIRED_LEGACY_CONSERVATION_INVARIANTS
        ]
        if all(status == "passed" for status in full_statuses):
            expected_full_status = "complete"
        elif any(status == "failed" for status in full_statuses):
            expected_full_status = "failed"
        else:
            expected_full_status = "not_represented"
        if receipt.get("full_conservation_status") != expected_full_status:
            errors.append(
                "full conservation status does not match required invariant statuses"
            )
        represented_statuses = [
            item.get("status")
            for key, item in check_by_invariant.items()
            if key not in REQUIRED_LEGACY_CONSERVATION_INVARIANTS
        ]
        recomputed_status = (
            "failed"
            if not represented_statuses or any(item != "passed" for item in represented_statuses)
            else "complete_for_represented_contracts"
        )
        if receipt.get("status") != recomputed_status:
            errors.append("conservation receipt status does not match check statuses")
    if manifest_dir is not None:
        root = manifest_dir.resolve()
        for record in source_records:
            path = root / str(record.get("name"))
            if not path.is_file():
                errors.append(f"source manifest missing: {path.name}")
            else:
                if sha256_file(path) != record.get("sha256"):
                    errors.append(f"source manifest digest drifted: {path.name}")
                if path.stat().st_size != record.get("size_bytes"):
                    errors.append(f"source manifest size drifted: {path.name}")
    return errors


def validate_candidate_snapshot(
    envelope: Mapping[str, Any], *, manifest_dir: Path | None = None
) -> list[str]:
    return _validate_snapshot(
        envelope, manifest_dir=manifest_dir, frozen_r0=False
    )


def validate_frozen_r0_baseline(
    envelope: Mapping[str, Any], *, manifest_dir: Path | None = None
) -> list[str]:
    errors = _validate_snapshot(
        envelope, manifest_dir=manifest_dir, frozen_r0=True
    )
    if manifest_dir is not None and not errors:
        rebuilt = build_baseline(manifest_dir)
        if envelope.get("payload") != rebuilt.get("payload"):
            errors.append("frozen baseline payload differs from source-derived payload")
    return errors


def validate_baseline(
    envelope: Mapping[str, Any], *, manifest_dir: Path | None = None
) -> list[str]:
    """Backward-compatible name for strict frozen-R0 validation."""

    return validate_frozen_r0_baseline(envelope, manifest_dir=manifest_dir)


def compare_baselines(before: Mapping[str, Any], after: Mapping[str, Any]) -> dict[str, Any]:
    before_errors = validate_frozen_r0_baseline(before)
    after_errors = validate_candidate_snapshot(after)
    if before_errors or after_errors:
        raise BaselineContractError(
            f"cannot compare invalid baselines: before={before_errors!r}; after={after_errors!r}"
        )
    before_digest = before["integrity"]["payload_sha256"]
    after_digest = after["integrity"]["payload_sha256"]
    if after_digest != before_digest and after["payload"].get(
        "parent_payload_sha256"
    ) != before_digest:
        raise BaselineContractError(
            "changed candidate snapshot is not bound to the before payload digest"
        )
    before_rows = {
        item["baseline_row_id"]: item
        for item in before["payload"]["rows"]
    }
    after_rows = {
        item["baseline_row_id"]: item for item in after["payload"]["rows"]
    }
    before_ids = set(before_rows)
    after_ids = set(after_rows)
    layer_deltas: list[dict[str, Any]] = []
    artifact_deltas: list[dict[str, Any]] = []
    row_metadata_deltas: list[dict[str, Any]] = []
    for lineage_id in sorted(before_ids & after_ids):
        left = before_rows[lineage_id]
        right = after_rows[lineage_id]
        if left.get("layer_snapshot") != right.get("layer_snapshot"):
            layer_deltas.append(
                {
                    "baseline_row_id": lineage_id,
                    "before": left.get("layer_snapshot"),
                    "after": right.get("layer_snapshot"),
                }
            )
        if left.get("artifact_fingerprints") != right.get("artifact_fingerprints"):
            artifact_deltas.append(
                {
                    "baseline_row_id": lineage_id,
                    "before": left.get("artifact_fingerprints"),
                    "after": right.get("artifact_fingerprints"),
                    "identity_changed": False,
                }
            )
        metadata_fields = (
            "fixture_id",
            "kernel_class",
            "actual_support",
            "row_metadata",
            "identity",
            "stable_specialization_id",
            "parent_baseline_row_ids",
        )
        left_metadata = {key: left.get(key) for key in metadata_fields}
        right_metadata = {key: right.get(key) for key in metadata_fields}
        if left_metadata != right_metadata:
            row_metadata_deltas.append(
                {
                    "baseline_row_id": lineage_id,
                    "before": left_metadata,
                    "after": right_metadata,
                }
            )
    source_manifest_delta = (
        []
        if before["payload"].get("source_manifests")
        == after["payload"].get("source_manifests")
        else [
            {
                "before": before["payload"].get("source_manifests"),
                "after": after["payload"].get("source_manifests"),
            }
        ]
    )
    conservation_delta = (
        []
        if before["payload"].get("conservation_receipt")
        == after["payload"].get("conservation_receipt")
        else [
            {
                "before": before["payload"].get("conservation_receipt"),
                "after": after["payload"].get("conservation_receipt"),
            }
        ]
    )
    before_row_order = [item["baseline_row_id"] for item in before["payload"]["rows"]]
    after_row_order = [item["baseline_row_id"] for item in after["payload"]["rows"]]
    row_order_delta = (
        []
        if before_row_order == after_row_order
        else [{"before": before_row_order, "after": after_row_order}]
    )
    known_payload_fields = {
        "kind",
        "tileops_revision",
        "scan_policy",
        "identity_schema",
        "parent_payload_sha256",
        "source_manifests",
        "row_count",
        "rows",
        "conservation_receipt",
        "identity_promotions",
    }
    before_other = {
        key: value
        for key, value in before["payload"].items()
        if key not in known_payload_fields
    }
    after_other = {
        key: value
        for key, value in after["payload"].items()
        if key not in known_payload_fields
    }
    unclassified_payload_delta = (
        []
        if before_other == after_other
        else [{"before": before_other, "after": after_other}]
    )
    before_stable_ids = {
        item.get("stable_specialization_id")
        for item in before_rows.values()
        if item.get("stable_specialization_id")
    }
    after_stable_ids = {
        item.get("stable_specialization_id")
        for item in after_rows.values()
        if item.get("stable_specialization_id")
    }
    identity_promotions = after["payload"].get("identity_promotions") or []
    promotions_by_stable_id: dict[str, list[Mapping[str, Any]]] = {}
    for promotion in identity_promotions:
        parents = promotion.get("parent_baseline_row_ids") or []
        if not set(parents) <= before_ids:
            raise BaselineContractError(
                f"identity promotion references unknown baseline lineage: {parents!r}"
            )
        child_id = promotion.get("child_baseline_row_id")
        stable_id = promotion.get("stable_specialization_id")
        if (
            child_id not in after_rows
            or after_rows[child_id].get("stable_specialization_id") != stable_id
            or sorted(after_rows[child_id].get("parent_baseline_row_ids") or [])
            != parents
        ):
            raise BaselineContractError(
                f"identity promotion is inconsistent with child row: {promotion!r}"
            )
        promotions_by_stable_id.setdefault(stable_id, []).append(promotion)
    for stable_id, promotions in promotions_by_stable_id.items():
        if len(promotions) != 1:
            raise BaselineContractError(
                f"stable specialization has multiple identity promotions: {stable_id}"
            )
    for lineage_id in sorted(before_ids & after_ids):
        old_stable_id = before_rows[lineage_id].get("stable_specialization_id")
        new_stable_id = after_rows[lineage_id].get("stable_specialization_id")
        if old_stable_id is None and new_stable_id is not None:
            promotions = promotions_by_stable_id.get(new_stable_id, [])
            if (
                len(promotions) != 1
                or lineage_id
                not in promotions[0].get("parent_baseline_row_ids", [])
            ):
                raise BaselineContractError(
                    "existing provisional lineage gained a stable specialization "
                    f"without a canonical identity promotion: {lineage_id}"
                )
    for stable_id in sorted(after_stable_ids - before_stable_ids):
        child_rows = [
            row
            for row in after_rows.values()
            if row.get("stable_specialization_id") == stable_id
        ]
        if len(child_rows) != 1:
            raise BaselineContractError(
                f"added stable specialization does not identify one child row: {stable_id}"
            )
        child = child_rows[0]
        child_lineage = child["baseline_row_id"]
        parents = set(child.get("parent_baseline_row_ids") or [])
        has_old_lineage_source = child_lineage in before_ids or bool(
            parents & before_ids
        )
        if has_old_lineage_source and len(
            promotions_by_stable_id.get(stable_id, [])
        ) != 1:
            raise BaselineContractError(
                "added stable specialization with old lineage source lacks exactly "
                f"one canonical identity promotion: {stable_id}"
            )
    result = {
        "schema_version": "1.0",
        "before_payload_sha256": before["integrity"]["payload_sha256"],
        "after_payload_sha256": after["integrity"]["payload_sha256"],
        "missing_lineage_ids": sorted(before_ids - after_ids),
        "added_lineage_ids": sorted(after_ids - before_ids),
        "missing_specialization_ids": sorted(before_stable_ids - after_stable_ids),
        "added_specialization_ids": sorted(after_stable_ids - before_stable_ids),
        "identity_promotions": identity_promotions,
        "layer_deltas": layer_deltas,
        "row_metadata_deltas": row_metadata_deltas,
        "artifact_fingerprint_deltas": artifact_deltas,
        "source_manifest_deltas": source_manifest_delta,
        "conservation_deltas": conservation_delta,
        "row_order_deltas": row_order_delta,
        "unclassified_payload_deltas": unclassified_payload_delta,
        "status": (
            "identical"
            if before["integrity"]["payload_sha256"]
            == after["integrity"]["payload_sha256"]
            else "changed"
        ),
    }
    structured_change_count = sum(
        len(result[key])
        for key in (
            "missing_specialization_ids",
            "added_specialization_ids",
            "missing_lineage_ids",
            "added_lineage_ids",
            "identity_promotions",
            "layer_deltas",
            "row_metadata_deltas",
            "artifact_fingerprint_deltas",
            "source_manifest_deltas",
            "conservation_deltas",
            "row_order_deltas",
            "unclassified_payload_deltas",
        )
    )
    if result["status"] == "changed" and structured_change_count == 0:
        raise BaselineContractError("changed baseline has no structured delta")
    return result


def publish_immutable(path: Path, envelope: Mapping[str, Any]) -> str:
    """Atomically publish once; identical replay is a no-op.

    A fully flushed same-directory temporary file is linked to the final name.
    Hard-link creation is atomic and fails when another publisher already owns the
    destination, so no check-then-overwrite window exists.
    """

    encoded = json.dumps(envelope, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    if path.exists():
        existing = load_json(path)
        if existing == envelope:
            return "already_present_identical"
        raise BaselineContractError(
            f"refusing to overwrite immutable baseline {path}; publish a new child manifest"
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="\n",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as stream:
            temporary_path = Path(stream.name)
            stream.write(encoded)
            stream.flush()
            os.fsync(stream.fileno())
        try:
            os.link(temporary_path, path)
            return "published"
        except FileExistsError:
            existing = load_json(path)
            if existing == envelope:
                return "already_present_identical"
            raise BaselineContractError(
                f"concurrent publisher owns different immutable baseline {path}"
            )
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


__all__ = [
    "BASELINE_KIND",
    "IDENTITY_SCHEMA",
    "SCHEMA_VERSION",
    "BaselineContractError",
    "baseline_row_id",
    "build_baseline",
    "canonical_json_bytes",
    "compare_baselines",
    "conservation_receipt",
    "load_json",
    "publish_immutable",
    "sha256_json",
    "specialization_identity_record",
    "stable_specialization_id",
    "validate_baseline",
    "validate_candidate_snapshot",
    "validate_frozen_r0_baseline",
]
