"""Summarize the W0 -> W1 TileOps Work-facet migration gate."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any


def _load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _profiles(payload: dict[str, Any]) -> dict[str, dict[str, Any]]:
    profiles = payload["profile_observations"]
    result = {item["kernel_class"]: item for item in profiles}
    if len(result) != len(profiles):
        raise ValueError("observation contains duplicate kernel classes")
    if payload.get("pytest_exitstatus") != 0:
        raise ValueError("observation pytest run did not complete")
    return result


def _stage_status(profile: dict[str, Any], stage: str) -> str | None:
    return next(
        (
            item["status"]
            for item in profile.get("stages", ())
            if item["stage"] == stage
        ),
        None,
    )


def _codes(profile: dict[str, Any]) -> frozenset[str]:
    return frozenset(
        diagnostic["code"]
        for stage in profile.get("stages", ())
        for diagnostic in stage.get("diagnostics", ())
    )


def _has_latency(profile: dict[str, Any]) -> bool:
    return any(
        request.get("native") is not None or bool(request.get("periodic"))
        for request in profile.get("numeric_requests", ())
    )


def _access_audit(profile: dict[str, Any]) -> dict[str, Any] | None:
    audit = profile.get("semantic_access_audit")
    return audit if type(audit) is dict and audit.get("status") == "complete" else None


def _work_facet_audit(profile: dict[str, Any]) -> dict[str, Any] | None:
    audit = profile.get("work_facet_audit")
    return audit if type(audit) is dict and audit.get("status") == "complete" else None


def _address_facet_records(profile: dict[str, Any]) -> list[dict[str, Any]]:
    audit = profile.get("work_facet_audit")
    if type(audit) is not dict or audit.get("status") != "complete":
        return []
    result = []
    for operation in audit.get("operations", ()):
        access = operation.get("access")
        if type(access) is not dict or (
            "DAG_WORK_POINTWISE_ADDRESS_NONINJECTIVE"
            not in access.get("diagnostic_codes", ())
        ):
            continue
        value = access.get("value")
        if (
            access.get("status") != "unsupported"
            or not access.get("evidence_ids")
            or type(value) is not dict
            or not value.get("unproved_access_ids")
        ):
            continue
        result.append(
            {
                "operation_id": operation.get("operation_id"),
                "access_scopes": value.get("access_scopes", []),
                "unproved_access_ids": value["unproved_access_ids"],
                "evidence_ids": access["evidence_ids"],
            }
        )
    return result


def _unmodeled_access_operation_ids(
    facet_audit: dict[str, Any], semantic_audit: dict[str, Any]
) -> list[str]:
    """Apply production component closure to serialized semantic/Work facts."""

    from tilesight_for_tilelang.lowering.components import (
        builtin_work_component_registry,
        consumed_access_scopes_by_work_kind,
    )
    from tilesight_for_tilelang.lowering.work import semantic_kind_to_work_kind

    consumed_by_kind = consumed_access_scopes_by_work_kind(
        builtin_work_component_registry()
    )
    semantic_kinds = {
        operation["operation_id"]: operation["kind"]
        for operation in semantic_audit["operations"]
    }
    result = []
    for operation in facet_audit["operations"]:
        compute = operation.get("compute")
        access = operation.get("access")
        if type(compute) is not dict or type(access) is not dict:
            raise ValueError("Work facet audit operation is malformed")
        compute_value = compute.get("value")
        access_value = access.get("value")
        if access_value is None:
            scopes: set[str] = set()
        elif type(access_value) is dict:
            scopes = set(access_value.get("access_scopes", ()))
        else:
            raise ValueError("Work facet access value is malformed")
        semantic_kind = semantic_kinds.get(operation["operation_id"])
        projected_kind = semantic_kind_to_work_kind(semantic_kind)
        work_kind = (
            compute_value.get("kind")
            if type(compute_value) is dict
            else projected_kind
        )
        if type(compute_value) is dict and projected_kind != work_kind:
            raise ValueError("semantic kind and compute Work kind disagree")
        consumed = consumed_by_kind.get(work_kind, frozenset())
        if not scopes.issubset(consumed):
            result.append(operation["operation_id"])
    return result


def _sorted(values: set[str]) -> list[str]:
    return sorted(values)


def build_summary(
    *,
    before_path: Path,
    after_path: Path,
    numeric_baseline_path: Path,
) -> dict[str, Any]:
    before_payload = _load(before_path)
    after_payload = _load(after_path)
    numeric_baseline = _load(numeric_baseline_path)
    before = _profiles(before_payload)
    after = _profiles(after_payload)
    if set(before) != set(after):
        raise ValueError("W0 and W1 observation class sets differ")

    before_partial = {
        name
        for name, profile in before.items()
        if _stage_status(profile, "readiness") == "partial"
    }
    after_partial = {
        name
        for name, profile in after.items()
        if _stage_status(profile, "readiness") == "partial"
    }
    address_affected = {
        name
        for name, profile in before.items()
        if "DAG_WORK_POINTWISE_ADDRESS_NONINJECTIVE" in _codes(profile)
    }
    after_address_diagnostics = {
        name
        for name, profile in after.items()
        if "DAG_WORK_POINTWISE_ADDRESS_NONINJECTIVE" in _codes(profile)
    }
    address_facet_records = {
        name: records
        for name, profile in after.items()
        if (records := _address_facet_records(profile))
    }
    direct_global = {
        name
        for name, profile in before.items()
        if (audit := _access_audit(profile)) is not None
        and audit["direct_global_nontransfer_operation_ids"]
    }
    unmodeled_access = {
        name
        for name, profile in after.items()
        if (facet_audit := _work_facet_audit(profile)) is not None
        and (semantic_audit := _access_audit(profile)) is not None
        and _unmodeled_access_operation_ids(facet_audit, semantic_audit)
    }
    explicit_transfer = {
        name
        for name, profile in before.items()
        if (audit := _access_audit(profile)) is not None
        and audit["explicit_transfer_operation_ids"]
    }
    component_unregistered = {
        name
        for name, profile in after.items()
        if "DAG_COMPONENT_UNREGISTERED" in _codes(profile)
    }
    relieved = before_partial - after_partial
    new_partial = after_partial - before_partial
    after_latency = {name for name, profile in after.items() if _has_latency(profile)}
    baseline_latency = set(numeric_baseline["latency_kernel_class_ids"])
    before_hard_failures = {
        name
        for name, profile in before.items()
        if _stage_status(profile, "entry") == "failed"
        or _stage_status(profile, "semantic") == "failed"
    }
    after_hard_failures = {
        name
        for name, profile in after.items()
        if _stage_status(profile, "entry") == "failed"
        or _stage_status(profile, "semantic") == "failed"
    }

    invariants = {
        "same_observed_class_set": set(before) == set(after),
        "no_new_entry_or_semantic_hard_failure": (
            after_hard_failures <= before_hard_failures
        ),
        "address_facets_have_direct_evidence": (
            set(address_facet_records) == address_affected
        ),
        "readiness_relief_has_no_unmodeled_access_service": not (
            relieved & unmodeled_access
        ),
        "component_gap_is_confined_to_unmodeled_access_service": (
            component_unregistered <= unmodeled_access
        ),
        "new_latency_has_no_unmodeled_access_service": not (
            after_latency & unmodeled_access
        ),
        "new_readiness_partial_is_confined_to_unmodeled_access_service": (
            new_partial <= unmodeled_access
        ),
        "withdrawn_latency_is_confined_to_unmodeled_access_service": (
            baseline_latency - after_latency <= unmodeled_access
        ),
    }
    if not all(invariants.values()):
        failed = sorted(name for name, passed in invariants.items() if not passed)
        raise ValueError(f"W1 facet gate failed invariants: {failed}")

    return {
        "schema_version": "tileops-work-facet-gate-summary/v2",
        "inputs": {
            "w0_observation": {
                "artifact_name": before_path.name,
                "sha256": _sha256(before_path),
            },
            "w1_observation": {
                "artifact_name": after_path.name,
                "sha256": _sha256(after_path),
            },
            "r6_numeric_summary": {
                "artifact_name": numeric_baseline_path.name,
                "sha256": _sha256(numeric_baseline_path),
            },
        },
        "counts": {
            "observed_classes": len(before),
            "w0_readiness_partial": len(before_partial),
            "w1_readiness_partial": len(after_partial),
            "readiness_relieved": len(relieved),
            "newly_blocked_unmodeled_access_service": len(new_partial),
            "address_affected": len(address_affected),
            "address_diagnostic_present_in_stage_report": len(
                after_address_diagnostics
            ),
            "address_with_direct_global_nontransfer": len(
                address_affected & direct_global
            ),
            "address_without_direct_global_nontransfer": len(
                address_affected - direct_global
            ),
            "address_relieved": len(address_affected - after_partial),
            "address_remaining_direct_global": len(
                address_affected & after_partial & direct_global
            ),
            "address_remaining_other_blocker": len(
                (address_affected & after_partial) - direct_global
            ),
            "component_unregistered": len(component_unregistered),
            "classes_with_unmodeled_access_service": len(unmodeled_access),
            "classes_with_explicit_transfer": len(explicit_transfer),
            "r6_latency_classes": len(baseline_latency),
            "w1_latency_classes": len(after_latency),
            "withdrawn_unmodeled_latency_classes": len(
                baseline_latency - after_latency
            ),
        },
        "sets": {
            "readiness_relieved": _sorted(relieved),
            "newly_blocked_unmodeled_access_service": _sorted(new_partial),
            "address_remaining_other_blocker": _sorted(
                (address_affected & after_partial) - direct_global
            ),
            "unmodeled_access_component_unregistered": _sorted(
                component_unregistered
            ),
            "address_affected": _sorted(address_affected),
            "direct_global_nontransfer": _sorted(direct_global),
            "unmodeled_access_service": _sorted(unmodeled_access),
            "retained_latency_classes": _sorted(baseline_latency & after_latency),
            "withdrawn_unmodeled_latency_classes": _sorted(
                baseline_latency - after_latency
            ),
            "new_latency_classes": _sorted(after_latency - baseline_latency),
        },
        "invariants": invariants,
        "facet_evidence": {
            name: address_facet_records[name] for name in sorted(address_facet_records)
        },
        "interpretation": {
            "readiness_relief": (
                "compute Work is no longer blocked by an unrequired local-access proof"
            ),
            "access_service_policy": (
                "an operation remains blocked whenever its selected component does not "
                "consume every observed address-space service"
            ),
            "withdrawn_latency_policy": (
                "R6 latencies that ignored direct-global non-transfer service are "
                "intentionally withdrawn, not treated as regressions"
            ),
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--before", type=Path, required=True)
    parser.add_argument("--after", type=Path, required=True)
    parser.add_argument("--numeric-baseline-summary", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    summary = build_summary(
        before_path=arguments.before,
        after_path=arguments.after,
        numeric_baseline_path=arguments.numeric_baseline_summary,
    )
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    arguments.output.write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
