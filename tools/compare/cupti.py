"""Auditable TileOps model-versus-CUPTI comparison helpers.

This module contains no profiling side effects.  It parses the two CSV reports
emitted by ``nsys stats``, enforces the single-kernel comparison contract, and
joins that evidence to one full-kernel model result.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import fmean, median, pstdev
from typing import Any

from tilesight_for_tilelang.contracts.runtime.cupti import CuptiKernelStatistics
from tilesight_for_tilelang.contracts.comparison import ModelCuptiComparison
from tilesight_for_tilelang.contracts.identity.workload import _is_prefixed_sha256, _validated_identity_payload, build_measurement_evidence_identity, build_prediction_identity, build_stable_workload_identity, canonical_call_arguments, canonical_semantic_entry_identity, seal_identity_payload, stable_json_digest, validate_measurement_evidence_identity, validate_prediction_identity, validate_stable_workload_identity, validation_case_identity
from tilesight_for_tilelang.report.comparison import compare_model_to_cupti, comparison_payload, duration_band, full_native_model_time






def _read_csv_rows(path: str | Path, header_prefix: str) -> list[dict[str, str]]:
    source = Path(path)
    lines = source.read_text(encoding="utf-8-sig", errors="strict").splitlines()
    try:
        header_index = next(
            index for index, line in enumerate(lines) if line.startswith(header_prefix)
        )
    except StopIteration as error:
        raise ValueError(f"no {header_prefix!r} CSV header in {source}") from error
    return list(csv.DictReader(lines[header_index:]))


def _linear_percentile(values: Sequence[float], percentile: float) -> float:
    """Return a deterministic linearly interpolated percentile."""

    if not values:
        raise ValueError("a percentile needs at least one value")
    if not 0.0 <= percentile <= 1.0:
        raise ValueError("percentile must be in [0, 1]")
    ordered = sorted(values)
    position = percentile * (len(ordered) - 1)
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def read_cupti_kernel_statistics(
    summary_path: str | Path,
    trace_path: str | Path,
    *,
    expected_instances: int,
    expected_kernel_name: str | None = None,
) -> CuptiKernelStatistics:
    """Parse and validate one artifact-identified CUPTI kernel capture.

    The formal path supplies ``expected_kernel_name`` from the compiled TileLang
    artifact.  Other CUDA activities may coexist in the capture, but exactly one
    summary identity and ``expected_instances`` trace rows must match that exact
    symbol.  Omitting the name retains the legacy single-activity parser for
    reading exploratory evidence only.
    """

    if expected_instances <= 0:
        raise ValueError("expected_instances must be positive")
    summary_rows = _read_csv_rows(summary_path, "Time (%)")
    if expected_kernel_name is None:
        matches = summary_rows
        if len(matches) != 1:
            raise ValueError(
                "CUPTI capture must contain exactly one kernel summary row; "
                f"found {len(matches)}"
            )
    else:
        matches = [row for row in summary_rows if row.get("Name") == expected_kernel_name]
        if len(matches) != 1:
            raise ValueError(
                "CUPTI capture must contain exactly one summary identity for "
                f"compiled symbol {expected_kernel_name!r}; found {len(matches)}"
            )
    summary = matches[0]
    summary_name = summary.get("Name", "")
    summary_instances = int(summary["Instances"])
    if summary_instances != expected_instances:
        raise ValueError(
            f"CUPTI summary has {summary_instances} launches, expected "
            f"{expected_instances}"
        )

    trace_rows = _read_csv_rows(trace_path, "Start (ns)")
    matching_trace_rows = [row for row in trace_rows if row.get("Name", "") == summary_name]
    if expected_kernel_name is None:
        trace_names = {row.get("Name", "") for row in trace_rows}
        if trace_names != {summary_name}:
            raise ValueError(
                "CUPTI summary/trace kernel identity mismatch: "
                f"summary={summary_name!r}, trace={sorted(trace_names)!r}"
            )
    if len(matching_trace_rows) != expected_instances:
        raise ValueError(
            f"CUPTI trace has {len(matching_trace_rows)} matching launches, expected "
            f"{expected_instances}"
        )
    launch_fields = (
        "GrdX",
        "GrdY",
        "GrdZ",
        "BlkX",
        "BlkY",
        "BlkZ",
        "Reg/Trd",
        "StcSMem (MB)",
        "DymSMem (MB)",
    )
    launch_signatures = {
        tuple((field, row.get(field, "")) for field in launch_fields)
        for row in matching_trace_rows
    }
    if len(launch_signatures) != 1:
        raise ValueError(
            "compiled symbol has more than one CUPTI launch signature: "
            f"{sorted(launch_signatures)!r}"
        )
    durations_s = tuple(
        float(row["Duration (ns)"]) * 1.0e-9 for row in matching_trace_rows
    )
    if not durations_s or not all(value > 0.0 and math.isfinite(value) for value in durations_s):
        raise ValueError("CUPTI trace contains a non-positive or non-finite duration")

    # The trace is the canonical sample set.  Summary values are checked only
    # for identity/count because nsys rounds its displayed aggregate columns.
    return CuptiKernelStatistics(
        kernel_name=summary_name,
        instances=len(durations_s),
        mean_s=fmean(durations_s),
        median_s=median(durations_s),
        p10_s=_linear_percentile(durations_s, 0.10),
        p90_s=_linear_percentile(durations_s, 0.90),
        minimum_s=min(durations_s),
        maximum_s=max(durations_s),
        standard_deviation_s=pstdev(durations_s),
        durations_s=durations_s,
        launch_signature=next(iter(launch_signatures)),
    )




def assign_input_size_terciles(
    rows: Iterable[tuple[str, int]],
) -> dict[str, str]:
    """Assign deterministic small/medium/large bins by observed input bytes."""

    ordered = sorted(rows, key=lambda item: (item[1], item[0]))
    if not ordered:
        return {}
    if any(size < 0 for _, size in ordered):
        raise ValueError("input byte counts cannot be negative")
    count = len(ordered)
    result: dict[str, str] = {}
    for index, (case_id, _) in enumerate(ordered):
        # Integer ranks produce bin counts that differ by at most one.
        rank = min(2, (3 * index) // count)
        result[case_id] = ("small", "medium", "large")[rank]
    return result




def file_sha256(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()




def retain_proven_owned_compute_pids(
    sample: dict[str, Any], owned_compute_pids: set[int]
) -> None:
    """Preserve ownership when an already-proven Nsight child is reparented."""

    current_pids = set(sample["compute_pids"])
    current_foreign = set(sample["foreign_compute_pids"])
    owned_compute_pids.update(current_pids - current_foreign)
    sample["foreign_compute_pids"] = sorted(current_foreign - owned_compute_pids)


























def seal_result_payload(result: Mapping[str, Any]) -> dict[str, Any]:
    """Return a copy with a digest covering every prior result field."""

    if "result_digest" in result:
        raise ValueError("result payload is already sealed")
    sealed = dict(result)
    sealed["result_digest"] = stable_json_digest(sealed)
    return sealed


def verify_result_payload(
    result: Mapping[str, Any],
    *,
    expected_case_identity: Mapping[str, Any],
    case_dir: str | Path,
) -> None:
    """Reject a resumed/override result whose identity or artifacts changed."""

    result_digest = result.get("result_digest")
    body = {key: value for key, value in result.items() if key != "result_digest"}
    if not isinstance(result_digest, str) or stable_json_digest(body) != result_digest:
        raise ValueError("result digest mismatch")
    if result.get("case_identity") != dict(expected_case_identity):
        raise ValueError("result case identity mismatch")
    inventory = result.get("artifact_inventory")
    if not isinstance(inventory, Mapping) or not inventory:
        raise ValueError("result has no artifact inventory")
    root = Path(case_dir).resolve()
    for name, raw in inventory.items():
        if not isinstance(name, str) or not isinstance(raw, Mapping):
            raise TypeError("invalid artifact inventory entry")
        relative = raw.get("relative_path")
        expected_digest = raw.get("sha256")
        if not isinstance(relative, str) or not isinstance(expected_digest, str):
            raise TypeError("artifact inventory entry lacks path or digest")
        path = (root / relative).resolve()
        if root not in path.parents or not path.is_file():
            raise ValueError(f"artifact path is missing or escapes case directory: {relative}")
        if file_sha256(path) != expected_digest:
            raise ValueError(f"artifact digest mismatch: {relative}")
