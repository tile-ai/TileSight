"""Display runtime evidence without measuring, estimating or comparing it."""
from __future__ import annotations

from dataclasses import fields
from typing import Any

from ...contracts.codec.json import content_digest
from ...contracts.codec.serialization import to_jsonable
from ...contracts.report import ReportTable, ReportViewModel
from ...contracts.runtime.cupti import CuptiKernelStatistics
from ...contracts.runtime.results import RuntimeResult


def build_runtime_report_view(value: RuntimeResult | dict[str, Any]) -> ReportViewModel:
    result = value if type(value) is RuntimeResult else RuntimeResult.from_payload(value)
    payload = result.payload()
    summary = ReportTable("summary", ("field", "value"), (
        ("schema_version", result.schema_version), ("result_kind", "runtime"),
        ("overall_status", result.status), ("request_id", result.request_id),
        ("request_digest", result.request_digest),
        ("stable_workload_identity_digest", result.identity["identity_digest"]),
        ("case_id", result.case_id), ("capture_id", result.capture_id),
        ("timing_scope", result.timing_scope), ("time_unit", "seconds"),
        ("measurement_method", result.measurement_method),
        ("statistics_method", result.statistics_method), ("session_id", result.session_id),
        ("reason", result.reason), ("environment", payload["environment"]),
    ))
    columns = tuple(member.name for member in fields(CuptiKernelStatistics))
    statistics = ReportTable("runtime_statistics", columns, (
        () if result.statistics is None else (
            tuple(to_jsonable(getattr(result.statistics, name)) for name in columns),
        )
    ))
    samples = ReportTable(
        "runtime_samples",
        ("request_id", "capture_id", "session_id", "sample_index", "duration_s", "timing_scope", "method"),
        tuple(
            (result.request_id, result.capture_id, result.session_id, index, duration, result.timing_scope, result.measurement_method)
            for index, duration in enumerate(
                () if result.statistics is None else result.statistics.durations_s, start=1
            )
        ),
    )
    evidence = ReportTable("runtime_evidence", ("kind", "value"), (
        ("stable_workload_identity", payload["identity"]),
        ("correlation_evidence", payload["correlation_evidence"]),
        *(("artifact", reference) for reference in result.artifacts),
    ))
    return ReportViewModel(
        schema_version=result.schema_version, overall_status=result.status,
        report_digest=content_digest(payload), tables=(summary, statistics, samples, evidence),
        # Duration samples have no absolute start times or phase attribution.
        timeline=(),
    )


__all__ = ["build_runtime_report_view"]
