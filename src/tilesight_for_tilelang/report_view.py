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


_RESULT_TABLES = {
    'periodic_regions',
    'native_grid',
    'hotspots',
    'scale_unit_timings',
    'memory_traffic',
    'cache_accesses',
}
_PROGRAM_TABLES = {'tile_operations'}


def _presentation_tables(
    tables: list[ReportTable], overview_rows: list[tuple[Any, ...]]
) -> tuple[ReportTable, ...]:
    tables.insert(
        1,
        _table(
            'overview',
            ('scope', 'metric', 'value', 'unit', 'status', 'basis'),
            overview_rows,
        ),
    )
    catalog_rows = []
    for table in tables:
        group = (
            'overview'
            if table.name == 'overview'
            else 'results'
            if table.name in _RESULT_TABLES
            else 'program'
            if table.name in _PROGRAM_TABLES
            else 'audit'
        )
        visibility = 'primary' if group != 'audit' else 'collapsed'
        catalog_rows.append((table.name, group, visibility, len(table.rows)))
    catalog_rows.append(
        ('table_catalog', 'audit', 'collapsed', len(catalog_rows) + 1)
    )
    tables.append(
        _table(
            'table_catalog',
            ('table_name', 'group', 'default_visibility', 'row_count'),
            catalog_rows,
        )
    )
    return tuple(tables)


def build_report_view_model(value: Any) -> ReportViewModel:
    """Validate one public report and flatten it without doing new analysis."""

    payload = _validated_payload(value)
    if payload['schema_version'] == 'tilesight-tilelang-source-profile/v1':
        from .source_report_view import build_source_report_view

        return build_source_report_view(payload)
    model = payload.get("model_performance")
    tables: list[ReportTable] = []
    timeline: list[TimelineEntry] = []
    entry = payload.get("entry")
    device = payload.get("device")
    calibration = payload.get("calibration")
    provenance = payload.get("analysis_provenance")
    semantic = (payload.get('semantic_plan') or {}).get('semantic') or {}
    kernel_id = semantic.get('kernel_id')
    overview_rows: list[tuple[Any, ...]] = [
        (
            'report',
            'overall_status',
            payload['overall_status'],
            None,
            payload['overall_status'],
            'validated public report',
        ),
        ('kernel', 'kernel_id', kernel_id, None, None, 'semantic program'),
    ]
    summary_rows: list[tuple[Any, ...]] = [
        ("schema_version", payload["schema_version"]),
        ("overall_status", payload["overall_status"]),
        ("model_report_status", None if model is None else model["status"]),
        ("model_report_schema", None if model is None else model["schema_version"]),
        (
            "model_evidence_digest",
            None if model is None else model["model_evidence_digest"],
        ),
        (
            "semantic_facts_digest",
            None if model is None else model["semantic_facts_digest"],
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
        _presentation_tables(tables, overview_rows)
        return ReportViewModel(
            payload["schema_version"], payload["overall_status"], None, tuple(tables), ()
        )

    requests_rows: list[tuple[Any, ...]] = []
    operation_rows: list[tuple[Any, ...]] = []
    operation_access_rows: list[tuple[Any, ...]] = []
    operation_buffer_rows: list[tuple[Any, ...]] = []
    operation_phase_rows: list[tuple[Any, ...]] = []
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
    hotspot_candidates: list[tuple[Any, ...]] = []
    hierarchy_totals: dict[tuple[str, str, str], float] = {}
    hierarchy_memory_rows: list[tuple[Any, ...]] = []
    scale_rows: list[tuple[Any, ...]] = []
    diagnosis_metric_rows: list[tuple[Any, ...]] = []
    evidence_rows: list[tuple[Any, ...]] = []
    assumption_rows: list[tuple[Any, ...]] = []
    diagnostic_rows: list[tuple[Any, ...]] = []

    for request in model["request_reports"]:
        request_id = request["request_id"]
        overview_rows.append(
            (
                request_id,
                'request_status',
                request['status'],
                None,
                request['status'],
                request['numeric_scope'],
            )
        )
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
        for operation in request["tile_operations"]:
            operation_rows.append(
                (
                    request_id,
                    operation["operation_id"],
                    operation["stable_id"],
                    operation["kind"],
                    operation["region_id"],
                    operation["domain_id"],
                    operation["logical_shape"],
                    operation["primitive_identity"],
                    operation["call_identity"],
                    operation["side_effect_status"],
                    operation["phase_relation"],
                    operation["cost_attribution"],
                    "|".join(operation["work_kinds"]),
                    "|".join(operation["resource_kinds"]),
                    operation["source_kind"],
                    operation["source_extractor_id"],
                    operation["source_checkpoint"],
                    operation["source_confidence"],
                    operation["source_ref"],
                    operation["source_extractor_version"],
                )
            )
            operation_access_rows.extend(
                (
                    request_id,
                    operation["operation_id"],
                    access["access_id"],
                    access["buffer_id"],
                    access["access_kind"],
                    access["requested_transport"],
                    access["region_shape"],
                    access["predicate_expr_id"],
                )
                for access in operation["accesses"]
            )
            operation_buffer_rows.extend(
                (
                    request_id,
                    operation["operation_id"],
                    buffer["buffer_id"],
                    buffer["stable_id"],
                    buffer["name"],
                    buffer["shape"],
                    buffer["dtype"],
                    buffer["scope"],
                    buffer["role"],
                    "|".join(buffer["access_ids"]),
                )
                for buffer in operation["buffers"]
            )
            for phase_id in operation["phase_ids"]:
                bound_phase = phase_by_id[phase_id]
                if not bound_phase["timings"]:
                    operation_phase_rows.append(
                        (
                            request_id,
                            operation["operation_id"],
                            phase_id,
                            None,
                            None,
                            None,
                            operation["phase_relation"],
                            operation["cost_attribution"],
                        )
                    )
                for timing in bound_phase["timings"]:
                    operation_phase_rows.append(
                        (
                            request_id,
                            operation["operation_id"],
                            phase_id,
                            timing["context_digest"],
                            timing["modeled_latency_s"],
                            (
                                timing["modeled_latency_s"]
                                if operation["cost_attribution"]
                                == "exact_phase_binding"
                                else None
                            ),
                            operation["phase_relation"],
                            operation["cost_attribution"],
                        )
                    )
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
                hotspot_candidates.append(
                    (
                        request_id,
                        timing["context_digest"],
                        phase["phase_id"],
                        timing["modeled_latency_s"],
                        "|".join(phase["work_kinds"]),
                        "|".join(
                            item["resource"] for item in timing["resources"]
                        ),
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
                for service in timing["resources"]:
                    key = (
                        request_id,
                        timing["context_digest"],
                        service["resource"],
                    )
                    hierarchy_totals[key] = (
                        hierarchy_totals.get(key, 0.0) + service["service_time_s"]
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
            bounds = {
                "resource": region["resource_ii_s"],
                "recurrence": region["recurrence_ii_s"],
                "pipeline_credit": region["credit_ii_s"],
            }
            limiting_value = max(bounds.values())
            limiting_bound = "|".join(
                name for name, value in bounds.items() if value == limiting_value
            )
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
                    limiting_bound,
                    region["search_complete"],
                    region["orderings_explored"],
                )
            )
            starts = dict(region["phase_starts"])
            overview_rows.extend(
                (
                    (
                        request_id,
                        'steady_ii',
                        region['selected_ii_s'],
                        's',
                        'complete' if region['search_complete'] else 'partial',
                        region['region_id'],
                    ),
                    (
                        request_id,
                        'limiting_bound',
                        limiting_bound,
                        None,
                        None,
                        'max(resource, recurrence, pipeline_credit)',
                    ),
                )
            )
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
            scale_rows.extend(
                (
                    request_id,
                    scale,
                    native[field],
                    basis,
                )
                for scale, field, basis in (
                    ("work_unit", "per_work_unit_s", "modeled work assigned to one logical work unit"),
                    ("resident_group", "resident_group_s", "concurrently resident work on one logical slot"),
                    ("tail_wave", "tail_wave_s", "last partially occupied grid wave"),
                    ("kernel_body", "kernel_body_s", "all modeled GPU grid waves"),
                    ("kernel_total", "total_s", "kernel body plus launch and host dispatch"),
                )
            )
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
            hierarchy_memory_rows.extend(
                (
                    request_id,
                    None,
                    level,
                    metric,
                    traffic[field],
                    "bytes",
                    "predicted_hierarchy_traffic",
                )
                for level, metric, field in (
                    ("logical_payload", "read_bytes", "payload_read_bytes"),
                    ("logical_payload", "write_bytes", "payload_write_bytes"),
                    ("l1_5", "request_bytes", "l1_5_request_bytes"),
                    ("l2", "request_bytes", "l2_request_bytes"),
                    ("dram", "read_bytes", "ddr_read_bytes"),
                    ("dram", "write_bytes", "ddr_write_bytes"),
                )
            )
        if native is not None:
            overview_rows.extend(
                (
                    (
                        request_id,
                        'kernel_total',
                        native['total_s'],
                        's',
                        request['status'],
                        'whole kernel model',
                    ),
                    (
                        request_id,
                        'tail_factor',
                        native['tail_factor'],
                        'ratio',
                        None,
                        'tail work units / wave capacity',
                    ),
                )
            )
        overview_rows.append(
            (
                request_id,
                'memory_status',
                memory['status'],
                None,
                memory['status'],
                'request memory analysis',
            )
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

    hotspot_rows: list[tuple[Any, ...]] = []
    rank_by_context: dict[tuple[str, str], int] = {}
    for item in sorted(hotspot_candidates, key=lambda value: (value[0], value[1], -value[3], value[2])):
        key = (item[0], item[1])
        rank_by_context[key] = rank_by_context.get(key, 0) + 1
        hotspot_rows.append((*item[:2], rank_by_context[key], *item[2:]))
    hierarchy_rows = [
        (
            key[0],
            key[1],
            key[2],
            "service_demand",
            service_time,
            "s",
            "summed_resource_service_demand_not_elapsed_time",
        )
        for key, service_time in sorted(hierarchy_totals.items())
    ] + hierarchy_memory_rows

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
            _table("tile_operations", ("request_id", "operation_id", "stable_id", "operation_kind", "region_id", "domain_id", "logical_shape", "primitive_identity", "call_identity", "side_effect_status", "phase_relation", "cost_attribution", "work_kinds", "resource_kinds", "source_kind", "source_extractor_id", "source_checkpoint", "source_confidence", "source_ref", "source_extractor_version"), operation_rows),
            _table("tile_operation_accesses", ("request_id", "operation_id", "access_id", "buffer_id", "access_kind", "requested_transport", "region_shape", "predicate_expr_id"), operation_access_rows),
            _table("tile_operation_buffers", ("request_id", "operation_id", "buffer_id", "stable_id", "buffer_name", "buffer_shape", "dtype", "scope", "role", "access_ids"), operation_buffer_rows),
            _table("tile_operation_phase_bindings", ("request_id", "operation_id", "phase_id", "context_digest", "bound_phase_latency_s", "attributed_operation_latency_s", "phase_relation", "cost_attribution"), operation_phase_rows),
            _table("phases", ("request_id", "phase_id", "region_id", "actor_id", "placement", "operation_kinds", "work_kinds", "cost_status"), phases_rows),
            _table("phase_timings", ("request_id", "phase_id", "context_digest", "modeled_latency_s"), timing_rows),
            _table("resources", ("request_id", "phase_id", "context_digest", "resource", "offset_s", "service_time_s"), resource_rows),
            _table("actors", ("request_id", "actor_id", "phase_id", "sequence_index"), actor_rows),
            _table("regions", ("request_id", "region_id", "kind", "parent_region_id", "periodic_region_id", "phase_ids"), region_rows),
            _table("dependencies", ("request_id", "dependency_id", "source_phase_id", "source_event", "target_phase_id", "target_event", "kind", "iteration_distance"), dependency_rows),
            _table("carries", ("request_id", "carry_id", "state_id", "source_phase_id", "target_phase_id", "iteration_distance"), carry_rows),
            _table("pipeline_buffers", ("request_id", "pipeline_id", "buffer_fact_id", "capacity", "acquire_phase_id", "release_phase_id"), pipeline_rows),
            _table("resource_orders", ("request_id", "resource", "policy", "sequence_index", "phase_id"), order_rows),
            _table("periodic_regions", ("request_id", "region_id", "selected_ii_s", "best_ii_s", "worst_ii_s", "resource_ii_s", "recurrence_ii_s", "credit_ii_s", "limiting_bound", "search_complete", "orderings_explored"), periodic_rows),
            _table("native_grid", ("request_id", "kernel_body_s", "launch_s", "host_dispatch_s", "total_s", "per_work_unit_s", "resident_group_s", "sm_count", "work_units", "physical_programs", "active_work_units", "active_physical_ctas", "resident_ctas_per_sm", "effective_resident_ctas_per_sm", "wave_capacity", "waves", "full_waves", "tail_work_units", "tail_factor", "tail_wave_s"), native_rows),
            _table("hotspots", ("request_id", "context_digest", "rank", "phase_id", "modeled_latency_s", "work_kinds", "resource_kinds"), hotspot_rows),
            _table("hardware_hierarchy", ("request_id", "context_digest", "hierarchy_level", "metric", "value", "unit", "aggregation_semantics"), hierarchy_rows),
            _table("scale_unit_timings", ("request_id", "scale_unit", "modeled_latency_s", "basis"), scale_rows),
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
        _presentation_tables(tables, overview_rows),
        tuple(timeline),
    )


def _validated_payload(value: Any) -> dict[str, Any]:
    from .source_profile import SourceTileSightProfile
    from .source_report_view import validate_source_report_payload

    if isinstance(value, SourceTileSightProfile):
        value = value.payload()
    if isinstance(value, dict) and value.get('schema_version') == 'tilesight-tilelang-source-profile/v1':
        return validate_source_report_payload(value)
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
