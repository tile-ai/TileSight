"""One validated view model shared by CSV and HTML report renderers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .public_contracts import AdapterProfileReport
from .report_validation import require_valid_report, require_valid_report_payload


@dataclass(frozen=True)
class ReportTable:
    name: str
    columns: tuple[str, ...]
    rows: tuple[tuple[Any, ...], ...]

    def __post_init__(self) -> None:
        if not self.name or not self.columns or len(self.columns) != len(set(self.columns)):
            raise ValueError("report table requires a name and unique columns")
        if any(len(row) != len(self.columns) for row in self.rows):
            raise ValueError(f"table {self.name!r} contains a malformed row")


@dataclass(frozen=True)
class TimelineResourceLane:
    resource: str
    offset_s: float
    service_time_s: float


@dataclass(frozen=True)
class TimelineEntry:
    request_id: str
    region_id: str
    phase_id: str
    start_s: float
    duration_s: float
    period_s: float
    resources: tuple[TimelineResourceLane, ...]


@dataclass(frozen=True)
class ReportViewModel:
    schema_version: str
    overall_status: str
    report_digest: str | None
    tables: tuple[ReportTable, ...]
    timeline: tuple[TimelineEntry, ...]


def _table(name: str, columns: tuple[str, ...], rows: list[tuple[Any, ...]]) -> ReportTable:
    return ReportTable(name, columns, tuple(rows))


def _diagnostic_rows(
    rows: list[tuple[Any, ...]], owner: str, values: list[dict[str, Any]]
) -> None:
    rows.extend(
        (
            owner,
            item.get("code"),
            item.get("severity"),
            item.get("stage"),
            item.get("boundary"),
            item.get("message"),
        )
        for item in values
    )


def build_report_view_model(value: Any) -> ReportViewModel:
    """Validate one public report and flatten it without doing new analysis."""

    payload = _validated_payload(value)
    model = payload.get("model_performance")
    tables: list[ReportTable] = []
    timeline: list[TimelineEntry] = []
    entry = payload.get("entry")
    device = payload.get("device")
    calibration = payload.get("calibration")
    provenance = payload.get("analysis_provenance")
    summary_rows: list[tuple[Any, ...]] = [
        ("schema_version", payload["schema_version"]),
        ("overall_status", payload["overall_status"]),
        ("model_report_status", None if model is None else model["status"]),
        ("model_report_schema", None if model is None else model["schema_version"]),
        (
            "model_evidence_digest",
            None if model is None else model["model_evidence_digest"],
        ),
        ("model_report_digest", None if model is None else model["report_digest"]),
    ]
    if entry is not None:
        summary_rows.extend(
            (
                ("kernel_file", entry["canonical_file"]),
                ("kernel_function", entry["function_qualname"]),
                ("prim_func", entry["prim_func_name"]),
                ("prim_func_structural_hash", entry["prim_func_structural_hash"]),
            )
        )
    if device is not None:
        summary_rows.extend(
            (
                ("device_name", device["name"]),
                ("device_ordinal", device["ordinal"]),
                (
                    "device_compute_capability",
                    ".".join(str(item) for item in device["compute_capability"]),
                ),
                ("device_sm_count", device["sm_count"]),
                ("device_total_memory_bytes", device["total_memory_bytes"]),
            )
        )
    if calibration is not None:
        summary_rows.extend(
            (
                ("calibration_profile_id", calibration["profile_id"]),
                ("calibration_profile_digest", calibration["profile_digest"]),
                ("calibration_target_arch", calibration["target_arch"]),
                ("calibration_gpu_name", calibration["gpu_name"]),
                ("calibration_sm_clock_mhz", calibration["sm_clock_mhz"]),
                ("calibration_clock_lock_state", calibration["clock_lock_state"]),
            )
        )
    if provenance is not None:
        summary_rows.extend(
            (
                ("adapter_version", provenance["adapter_version"]),
                ("tilelang_version", provenance["tilelang_version"]),
                ("tilesight_version", provenance["tilesight_version"]),
            )
        )
    tables.append(
        _table(
            "summary",
            ("name", "value"),
            summary_rows,
        )
    )
    if model is None:
        return ReportViewModel(
            payload["schema_version"], payload["overall_status"], None, tuple(tables), ()
        )

    requests_rows: list[tuple[Any, ...]] = []
    phases_rows: list[tuple[Any, ...]] = []
    timing_rows: list[tuple[Any, ...]] = []
    resource_rows: list[tuple[Any, ...]] = []
    actor_rows: list[tuple[Any, ...]] = []
    region_rows: list[tuple[Any, ...]] = []
    dependency_rows: list[tuple[Any, ...]] = []
    carry_rows: list[tuple[Any, ...]] = []
    pipeline_rows: list[tuple[Any, ...]] = []
    order_rows: list[tuple[Any, ...]] = []
    periodic_rows: list[tuple[Any, ...]] = []
    native_rows: list[tuple[Any, ...]] = []
    traffic_rows: list[tuple[Any, ...]] = []
    cache_rows: list[tuple[Any, ...]] = []
    diagnosis_metric_rows: list[tuple[Any, ...]] = []
    evidence_rows: list[tuple[Any, ...]] = []
    assumption_rows: list[tuple[Any, ...]] = []
    diagnostic_rows: list[tuple[Any, ...]] = []

    for request in model["request_reports"]:
        request_id = request["request_id"]
        requests_rows.append(
            (
                request_id,
                request["request_scope"],
                request["executable_scope"],
                request["numeric_scope"],
                request["status"],
                request["error_code"],
                len(request["phases"]),
            )
        )
        graph = request["official_graph"]
        phase_by_id = {item["phase_id"]: item for item in request["phases"]}
        for phase in request["phases"]:
            phases_rows.append(
                (
                    request_id,
                    phase["phase_id"],
                    phase["region_id"],
                    phase["actor_id"],
                    phase["placement"],
                    "|".join(phase["semantic_operation_kinds"]),
                    "|".join(phase["work_kinds"]),
                    phase["cost_status"],
                )
            )
            for timing in phase["timings"]:
                timing_rows.append(
                    (
                        request_id,
                        phase["phase_id"],
                        timing["context_digest"],
                        timing["modeled_latency_s"],
                    )
                )
                resource_rows.extend(
                    (
                        request_id,
                        phase["phase_id"],
                        timing["context_digest"],
                        service["resource"],
                        service["offset_s"],
                        service["service_time_s"],
                    )
                    for service in timing["resources"]
                )
        if graph is not None:
            actor_rows.extend(
                (request_id, actor_id, phase_id, position)
                for actor_id, sequence in graph["actor_sequences"]
                for position, phase_id in enumerate(sequence)
            )
            region_rows.extend(
                (
                    request_id,
                    item["region_id"],
                    item["kind"],
                    item["parent_region_id"],
                    item["periodic_region_id"],
                    "|".join(item["phase_ids"]),
                )
                for item in graph["region_memberships"]
            )
            dependency_rows.extend(
                (
                    request_id,
                    item["dependency_id"],
                    item["source_phase_id"],
                    item["source_event"],
                    item["target_phase_id"],
                    item["target_event"],
                    item["kind"],
                    item["iteration_distance"],
                )
                for item in graph["dependencies"]
            )
            carry_rows.extend(
                (
                    request_id,
                    item["carry_id"],
                    item["state_id"],
                    item["source_phase_id"],
                    item["target_phase_id"],
                    item["iteration_distance"],
                )
                for item in graph["carries"]
            )
            pipeline_rows.extend(
                (
                    request_id,
                    item["pipeline_id"],
                    item["buffer_fact_id"],
                    item["capacity"],
                    item["acquire_phase_id"],
                    item["release_phase_id"],
                )
                for item in graph["pipeline_buffers"]
            )
            order_rows.extend(
                (
                    request_id,
                    item["resource"],
                    item["policy"],
                    position,
                    phase_id,
                )
                for item in graph["resource_orders"]
                for position, phase_id in enumerate(item["phase_ids"])
            )
        for region in request["periodic_regions"]:
            periodic_rows.append(
                (
                    request_id,
                    region["region_id"],
                    region["selected_ii_s"],
                    region["best_ii_s"],
                    region["worst_ii_s"],
                    region["resource_ii_s"],
                    region["recurrence_ii_s"],
                    region["credit_ii_s"],
                    region["search_complete"],
                    region["orderings_explored"],
                )
            )
            starts = dict(region["phase_starts"])
            for phase_id, start in starts.items():
                phase = phase_by_id.get(phase_id)
                if phase is None or len(phase["timings"]) != 1:
                    continue
                timing = phase["timings"][0]
                timeline.append(
                    TimelineEntry(
                        request_id,
                        region["region_id"],
                        phase_id,
                        start,
                        timing["modeled_latency_s"],
                        region["selected_ii_s"],
                        tuple(
                            TimelineResourceLane(
                                item["resource"],
                                item["offset_s"],
                                item["service_time_s"],
                            )
                            for item in timing["resources"]
                        ),
                    )
                )
        native = request["whole_kernel"]
        if native is not None:
            native_fields = (
                "kernel_body_s", "launch_s", "host_dispatch_s", "total_s",
                "per_work_unit_s", "resident_group_s", "sm_count", "work_units",
                "physical_programs", "active_work_units", "active_physical_ctas",
                "resident_ctas_per_sm", "effective_resident_ctas_per_sm",
                "wave_capacity", "waves", "full_waves", "tail_work_units",
                "tail_factor", "tail_wave_s",
            )
            native_rows.append((request_id, *(native[name] for name in native_fields)))
        memory = request["memory"]
        for hierarchy in memory["hierarchy"]:
            traffic = hierarchy["traffic"]
            traffic_rows.append(
                (
                    request_id,
                    hierarchy["evidence_digest"],
                    traffic["payload_read_bytes"],
                    traffic["payload_write_bytes"],
                    traffic["l1_5_request_bytes"],
                    traffic["l2_request_bytes"],
                    traffic["ddr_read_bytes"],
                    traffic["ddr_write_bytes"],
                    traffic["transaction_amplification_bytes"],
                    traffic["l2_request_amplification"],
                    traffic["ddr_traffic_amplification"],
                )
            )
            cache_rows.extend(
                (
                    request_id,
                    hierarchy["evidence_digest"],
                    item["access_name"],
                    item["resolved_phase_id"],
                    item["l1_5_hit_rate"],
                    item["l2_hit_rate_of_l1_5_misses"],
                    item["ddr_miss_rate"],
                    item["traffic"]["l2_request_bytes"],
                )
                for item in hierarchy["accesses"]
            )
        assumption_rows.extend(
            (request_id, "request", item) for item in request["assumptions"]
        )
        assumption_rows.extend(
            (request_id, "request_limit", item) for item in request["limitations"]
        )
        assumption_rows.extend(
            (request_id, "memory", item) for item in memory["assumptions"]
        )
        _diagnostic_rows(diagnostic_rows, request_id, request["diagnostics"])

    diagnosis_rows = [
        (
            item["diagnosis_id"], item["request_id"], item["kind"], item["status"],
            item["severity"], item["scope_kind"], item["scope_id"], item["summary"],
        )
        for item in model["diagnoses"]
    ]
    for item in model["diagnoses"]:
        for metric_group in ("modeled_values", "observed_values", "derived_values"):
            diagnosis_metric_rows.extend(
                (
                    item["diagnosis_id"],
                    item["request_id"],
                    metric_group,
                    metric["name"],
                    metric["value"],
                    metric["unit"],
                    metric["source"],
                )
                for metric in item[metric_group]
            )
        assumption_rows.extend(
            (item["request_id"], item["diagnosis_id"], value)
            for value in (*item["assumptions"], *item["limitations"])
        )
    _diagnostic_rows(diagnostic_rows, "model_report", model["diagnostics"])
    evidence_rows.extend(
        (item["kind"], item["evidence_id"], item["digest"], item["locality"])
        for item in model["evidence_inventory"]
    )

    tables.extend(
        (
            _table("requests", ("request_id", "request_scope", "executable_scope", "numeric_scope", "status", "error_code", "phase_count"), requests_rows),
            _table("phases", ("request_id", "phase_id", "region_id", "actor_id", "placement", "operation_kinds", "work_kinds", "cost_status"), phases_rows),
            _table("phase_timings", ("request_id", "phase_id", "context_digest", "modeled_latency_s"), timing_rows),
            _table("resources", ("request_id", "phase_id", "context_digest", "resource", "offset_s", "service_time_s"), resource_rows),
            _table("actors", ("request_id", "actor_id", "phase_id", "sequence_index"), actor_rows),
            _table("regions", ("request_id", "region_id", "kind", "parent_region_id", "periodic_region_id", "phase_ids"), region_rows),
            _table("dependencies", ("request_id", "dependency_id", "source_phase_id", "source_event", "target_phase_id", "target_event", "kind", "iteration_distance"), dependency_rows),
            _table("carries", ("request_id", "carry_id", "state_id", "source_phase_id", "target_phase_id", "iteration_distance"), carry_rows),
            _table("pipeline_buffers", ("request_id", "pipeline_id", "buffer_fact_id", "capacity", "acquire_phase_id", "release_phase_id"), pipeline_rows),
            _table("resource_orders", ("request_id", "resource", "policy", "sequence_index", "phase_id"), order_rows),
            _table("periodic_regions", ("request_id", "region_id", "selected_ii_s", "best_ii_s", "worst_ii_s", "resource_ii_s", "recurrence_ii_s", "credit_ii_s", "search_complete", "orderings_explored"), periodic_rows),
            _table("native_grid", ("request_id", "kernel_body_s", "launch_s", "host_dispatch_s", "total_s", "per_work_unit_s", "resident_group_s", "sm_count", "work_units", "physical_programs", "active_work_units", "active_physical_ctas", "resident_ctas_per_sm", "effective_resident_ctas_per_sm", "wave_capacity", "waves", "full_waves", "tail_work_units", "tail_factor", "tail_wave_s"), native_rows),
            _table("memory_traffic", ("request_id", "evidence_digest", "payload_read_bytes", "payload_write_bytes", "l1_5_request_bytes", "l2_request_bytes", "ddr_read_bytes", "ddr_write_bytes", "transaction_amplification_bytes", "l2_request_amplification", "ddr_traffic_amplification"), traffic_rows),
            _table("cache_accesses", ("request_id", "evidence_digest", "access_name", "phase_id", "l1_5_hit_rate", "l2_hit_rate", "ddr_miss_rate", "l2_request_bytes"), cache_rows),
            _table("diagnoses", ("diagnosis_id", "request_id", "kind", "status", "severity", "scope_kind", "scope_id", "summary"), diagnosis_rows),
            _table("diagnosis_metrics", ("diagnosis_id", "request_id", "metric_group", "name", "value", "unit", "source"), diagnosis_metric_rows),
            _table("evidence", ("kind", "evidence_id", "digest", "locality"), evidence_rows),
            _table("assumptions", ("request_id", "owner", "text"), assumption_rows),
            _table("diagnostics", ("owner", "code", "severity", "stage", "boundary", "message"), diagnostic_rows),
        )
    )
    return ReportViewModel(
        payload["schema_version"],
        payload["overall_status"],
        model["report_digest"],
        tuple(tables),
        tuple(timeline),
    )


def _validated_payload(value: Any) -> dict[str, Any]:
    if type(value) is AdapterProfileReport:
        return require_valid_report(value)
    return require_valid_report_payload(value)


__all__ = [
    "ReportTable",
    "ReportViewModel",
    "TimelineEntry",
    "TimelineResourceLane",
    "build_report_view_model",
]
