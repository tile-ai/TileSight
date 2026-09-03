"""Deterministic model-side diagnoses over the public evidence report."""

from __future__ import annotations

from dataclasses import dataclass, replace

from .public_contracts import (
    DiagnosisPolicySnapshot,
    EvidenceReference,
    ModelPerformanceReport,
    ModelRequestReport,
    NamedMetric,
    PerformanceDiagnosis,
    PolicyThreshold,
)


@dataclass(frozen=True)
class ModelDiagnosisPolicy:
    bound_tie_relative_tolerance: float = 0.05
    l2_request_amplification_ratio_threshold: float = 1.25
    ddr_traffic_amplification_ratio_threshold: float = 1.0
    transaction_amplification_bytes_threshold: float = 0.0
    overlap_ratio_threshold: float = 0.10
    tail_utilization_threshold: float = 0.80

    def snapshot(self) -> DiagnosisPolicySnapshot:
        return DiagnosisPolicySnapshot.create(
            policy_id="tilesight-tilelang-model-diagnosis",
            policy_version="1",
            thresholds=(
                PolicyThreshold(
                    "bound_tie_relative_tolerance",
                    self.bound_tie_relative_tolerance,
                    "ratio",
                ),
                PolicyThreshold(
                    "l2_request_amplification_ratio_threshold",
                    self.l2_request_amplification_ratio_threshold,
                    "ratio",
                ),
                PolicyThreshold(
                    "ddr_traffic_amplification_ratio_threshold",
                    self.ddr_traffic_amplification_ratio_threshold,
                    "ratio",
                ),
                PolicyThreshold(
                    "transaction_amplification_bytes_threshold",
                    self.transaction_amplification_bytes_threshold,
                    "bytes",
                ),
                PolicyThreshold(
                    "overlap_ratio_threshold",
                    self.overlap_ratio_threshold,
                    "ratio",
                ),
                PolicyThreshold(
                    "tail_utilization_threshold",
                    self.tail_utilization_threshold,
                    "ratio",
                ),
            ),
            resource_taxonomy_version="tilesight-logical-resources/v1",
        )


_COMPUTE_RESOURCES = frozenset({"tensor", "scalar_cuda", "sfu"})
_IO_RESOURCES = frozenset({"tma", "memory_copy", "ldst"})


def _metric(name: str, value: float, unit: str) -> NamedMetric:
    return NamedMetric(name, value, unit)  # type: ignore[arg-type]


def _diagnosis_id(request: ModelRequestReport, suffix: str) -> str:
    return f"diagnosis:{request.request_id}:{suffix}"


def _phase_refs(
    request: ModelRequestReport, phase_ids: set[str]
) -> tuple[EvidenceReference, ...]:
    values: dict[tuple[str, str], EvidenceReference] = {}
    for phase in request.phases:
        if phase.phase_id not in phase_ids:
            continue
        for timing in phase.timings:
            for item in (*timing.calibration_refs, *timing.memory_evidence_refs):
                values[(item.kind, item.evidence_id)] = item
    return tuple(values[key] for key in sorted(values))


def _pipeline(
    request: ModelRequestReport, policy: ModelDiagnosisPolicy
) -> PerformanceDiagnosis:
    if not request.periodic_regions:
        return PerformanceDiagnosis(
            _diagnosis_id(request, "pipeline"),
            request.request_id,
            "pipeline_bottleneck",
            "inconclusive",
            "info",
            "kernel",
            request.request_id,
            "没有周期调度结果，无法判断流水线的限制项。",
            limitations=("periodic schedule evidence is unavailable",),
        )
    region = max(request.periodic_regions, key=lambda item: item.selected_ii_s)
    bounds = {
        "resource": region.resource_ii_s,
        "recurrence": region.recurrence_ii_s,
        "credit": region.credit_ii_s,
    }
    maximum = max(bounds.values())
    tolerance = policy.bound_tie_relative_tolerance * max(maximum, 1.0e-30)
    limiting = tuple(
        name for name, value in bounds.items() if maximum - value <= tolerance
    )
    phase_ids = {name for name, _start in region.phase_starts}
    summary = "模型的流水线限制来自：" + "、".join(limiting) + "。"
    return PerformanceDiagnosis(
        _diagnosis_id(request, "pipeline"),
        request.request_id,
        "pipeline_bottleneck",
        "detected",
        "warning",
        "periodic_region",
        region.region_id,
        summary,
        modeled_values=tuple(
            _metric(f"{name}_ii", value, "s") for name, value in bounds.items()
        ),
        derived_values=(
            _metric("selected_ii", region.selected_ii_s, "s"),
            _metric("tie_tolerance", policy.bound_tie_relative_tolerance, "ratio"),
        ),
        evidence_refs=tuple(
            dict.fromkeys((*_phase_refs(request, phase_ids), *region.evidence_refs))
        ),
        assumptions=("比较的是模型下界和模型选择的周期，不是实测流水线。",),
    )


def _transfer(
    request: ModelRequestReport, policy: ModelDiagnosisPolicy
) -> PerformanceDiagnosis:
    memory = request.memory
    if not memory.used_for_latency or not memory.hierarchy:
        return PerformanceDiagnosis(
            _diagnosis_id(request, "transfer"),
            request.request_id,
            "transfer_anomaly",
            "inconclusive",
            "info",
            "kernel",
            request.request_id,
            "缓存与分层流量证据不足，无法判断跨层搬运是否异常。",
            limitations=((memory.reason or "memory hierarchy evidence is unavailable"),),
        )
    transaction = sum(
        item.traffic.transaction_amplification_bytes for item in memory.hierarchy
    )
    payload = sum(
        item.traffic.payload_read_bytes + item.traffic.payload_write_bytes
        for item in memory.hierarchy
    )
    l2 = sum(item.traffic.l2_request_bytes for item in memory.hierarchy)
    ddr = sum(
        item.traffic.ddr_read_bytes + item.traffic.ddr_write_bytes
        for item in memory.hierarchy
    )
    l2_ratio = 0.0 if payload == 0.0 else l2 / payload
    ddr_ratio = 0.0 if payload == 0.0 else ddr / payload
    detected = (
        transaction > policy.transaction_amplification_bytes_threshold
        or l2_ratio > policy.l2_request_amplification_ratio_threshold
        or ddr_ratio > policy.ddr_traffic_amplification_ratio_threshold
    )
    refs = tuple(
        EvidenceReference("memory.model", item.evidence_digest, item.evidence_digest, "local")
        for item in memory.hierarchy
    )
    return PerformanceDiagnosis(
        _diagnosis_id(request, "transfer"),
        request.request_id,
        "transfer_anomaly",
        "detected" if detected else "not_detected",
        "warning" if detected else "info",
        "kernel",
        request.request_id,
        "预测分层流量超过策略阈值。" if detected else "预测分层流量未超过策略阈值。",
        modeled_values=(
            _metric("payload_bytes", payload, "bytes"),
            _metric("transaction_amplification_bytes", transaction, "bytes"),
            _metric("l2_request_amplification", l2_ratio, "ratio"),
            _metric("ddr_traffic_amplification", ddr_ratio, "ratio"),
        ),
        evidence_refs=refs,
        assumptions=tuple(memory.assumptions),
    )


def _cache(request: ModelRequestReport) -> PerformanceDiagnosis:
    findings = request.memory.cache_findings
    if not request.memory.used_for_latency or not findings:
        return PerformanceDiagnosis(
            _diagnosis_id(request, "cache"),
            request.request_id,
            "cache_utilization",
            "inconclusive",
            "info",
            "kernel",
            request.request_id,
            "缓存命中率证据不足，无法判断缓存利用情况。",
            limitations=((request.memory.reason or "cache evidence is unavailable"),),
        )
    thresholds = {item.l2_hit_rate_threshold for item in findings}
    if len(thresholds) != 1:
        raise ValueError("one request contains inconsistent cache thresholds")
    detected = any(item.outcome == "predicted_issue" for item in findings)
    numeric = tuple(item for item in findings if item.observed_l2_hit_rate is not None)
    unresolved = any(item.outcome == "insufficient_evidence" for item in findings)
    refs = tuple(
        {
            item.evidence_digest: EvidenceReference(
                "memory.model",
                item.evidence_digest,
                item.evidence_digest,
                "local",
            )
            for item in numeric
            if item.evidence_digest is not None
        }.values()
    )
    status = "detected" if detected else "inconclusive" if unresolved else "not_detected"
    summary = (
        "至少一个访问的预测 L2 命中率低于阈值。"
        if detected
        else "部分访问缺少可比较的 L2 命中率。"
        if unresolved
        else "预测 L2 命中率均未低于阈值。"
    )
    return PerformanceDiagnosis(
        _diagnosis_id(request, "cache"),
        request.request_id,
        "cache_utilization",
        status,
        "warning" if detected else "info",
        "kernel",
        request.request_id,
        summary,
        modeled_values=tuple(
            _metric(
                f"l2_hit_rate_{index}",
                item.observed_l2_hit_rate,
                "ratio",
            )
            for index, item in enumerate(numeric)
            if item.observed_l2_hit_rate is not None
        ),
        derived_values=(
            _metric("l2_hit_rate_threshold", next(iter(thresholds)), "ratio"),
        ),
        evidence_refs=refs,
        assumptions=tuple(request.memory.assumptions),
        limitations=(
            ("one or more cache accesses have insufficient evidence",)
            if unresolved and not detected
            else ()
        ),
    )


def _fold_interval(start: float, duration: float, period: float) -> list[tuple[float, float]]:
    if duration <= 0.0:
        return []
    if duration >= period:
        return [(0.0, period)]
    start %= period
    end = start + duration
    if end <= period:
        return [(start, end)]
    return [(start, period), (0.0, end - period)]


def _union(intervals: list[tuple[float, float]]) -> list[tuple[float, float]]:
    result: list[list[float]] = []
    for start, end in sorted(intervals):
        if not result or start > result[-1][1]:
            result.append([start, end])
        else:
            result[-1][1] = max(result[-1][1], end)
    return [(start, end) for start, end in result]


def _length(intervals: list[tuple[float, float]]) -> float:
    return sum(end - start for start, end in intervals)


def _intersection_length(
    left: list[tuple[float, float]], right: list[tuple[float, float]]
) -> float:
    total = 0.0
    for a_start, a_end in left:
        for b_start, b_end in right:
            total += max(0.0, min(a_end, b_end) - max(a_start, b_start))
    return total


def _resource_class(resource: str) -> str | None:
    if resource in _COMPUTE_RESOURCES:
        return "compute"
    if resource in _IO_RESOURCES or resource.startswith("memory."):
        return "io"
    return None


def _overlap(
    request: ModelRequestReport, policy: ModelDiagnosisPolicy
) -> PerformanceDiagnosis:
    if not request.periodic_regions:
        return PerformanceDiagnosis(
            _diagnosis_id(request, "overlap"),
            request.request_id,
            "compute_io_overlap",
            "inconclusive",
            "info",
            "kernel",
            request.request_id,
            "没有带开始时间的周期调度结果，无法计算模型选择的计算与访存重叠。",
            limitations=("periodic schedule witness is unavailable",),
        )
    region = max(request.periodic_regions, key=lambda item: item.selected_ii_s)
    starts = dict(region.phase_starts)
    phases = {item.phase_id: item for item in request.phases}
    compute: list[tuple[float, float]] = []
    io: list[tuple[float, float]] = []
    unknown: set[str] = set()
    for phase_id, start in starts.items():
        phase = phases.get(phase_id)
        if phase is None or len(phase.timings) != 1:
            return PerformanceDiagnosis(
                _diagnosis_id(request, "overlap"), request.request_id,
                "compute_io_overlap", "inconclusive", "info",
                "periodic_region", region.region_id,
                "阶段耗时不能唯一对应周期调度，无法计算重叠。",
                limitations=("one timing per scheduled phase is required",),
            )
        timing = phase.timings[0]
        for service in timing.resources:
            category = _resource_class(service.resource)
            if category is None:
                unknown.add(service.resource)
                continue
            intervals = _fold_interval(
                start + service.offset_s,
                service.service_time_s,
                region.selected_ii_s,
            )
            (compute if category == "compute" else io).extend(intervals)
    if unknown:
        return PerformanceDiagnosis(
            _diagnosis_id(request, "overlap"), request.request_id,
            "compute_io_overlap", "inconclusive", "info",
            "periodic_region", region.region_id,
            "存在尚未归入计算或访存的资源，无法完整计算重叠。",
            limitations=("unknown resources: " + ", ".join(sorted(unknown)),),
        )
    compute_union = _union(compute)
    io_union = _union(io)
    compute_time = _length(compute_union)
    io_time = _length(io_union)
    overlap = _intersection_length(compute_union, io_union)
    compute_ratio = 0.0 if compute_time == 0.0 else overlap / compute_time
    io_ratio = 0.0 if io_time == 0.0 else overlap / io_time
    sufficient = min(compute_ratio, io_ratio) >= policy.overlap_ratio_threshold
    phase_ids = set(starts)
    return PerformanceDiagnosis(
        _diagnosis_id(request, "overlap"), request.request_id,
        "compute_io_overlap", "not_detected" if sufficient else "detected",
        "info" if sufficient else "warning", "periodic_region", region.region_id,
        "模型选择的计算与访存有明显重叠。" if sufficient else "模型选择的计算与访存重叠较少。",
        modeled_values=(
            _metric("compute_service_union", compute_time, "s"),
            _metric("io_service_union", io_time, "s"),
            _metric("overlap_time", overlap, "s"),
        ),
        derived_values=(
            _metric("compute_covered_ratio", compute_ratio, "ratio"),
            _metric("io_covered_ratio", io_ratio, "ratio"),
        ),
        evidence_refs=tuple(
            dict.fromkeys((*_phase_refs(request, phase_ids), *region.evidence_refs))
        ),
        assumptions=("重叠来自 TileSight 选择的调度，不代表实测执行顺序。",),
    )


def _cta_load_balance(request: ModelRequestReport) -> PerformanceDiagnosis:
    return PerformanceDiagnosis(
        _diagnosis_id(request, "load_balance_cta"),
        request.request_id,
        "load_imbalance",
        "inconclusive",
        "info",
        "cta",
        request.request_id,
        "当前模型没有活动线程数量和分支路径成本，无法判断 CTA 内负载不均。",
        limitations=("CTA divergence evidence is unavailable",),
    )


def _sm_load_balance(
    request: ModelRequestReport, policy: ModelDiagnosisPolicy
) -> PerformanceDiagnosis:
    whole = request.whole_kernel
    if whole is None:
        return PerformanceDiagnosis(
            _diagnosis_id(request, "load_balance_sm"), request.request_id,
            "load_imbalance", "not_evaluated", "info", "sm_wave",
            request.request_id,
            "本次报告没有完整网格结果，因此未执行 SM 尾波分析。",
            limitations=("whole-kernel wave evidence is unavailable",),
        )
    utilization = 1.0 if whole.tail_work_units == 0 else whole.tail_factor
    detected = utilization < policy.tail_utilization_threshold
    return PerformanceDiagnosis(
        _diagnosis_id(request, "load_balance_sm"), request.request_id,
        "load_imbalance", "detected" if detected else "not_detected",
        "warning" if detected else "info", "sm_wave", request.request_id,
        "预测尾波利用率低于阈值。" if detected else "预测尾波利用率未低于阈值。",
        modeled_values=(
            _metric("wave_capacity", whole.wave_capacity, "count"),
            _metric("tail_work_units", whole.tail_work_units, "count"),
            _metric("tail_utilization", utilization, "ratio"),
            _metric("tail_wave_time", whole.tail_wave_s, "s"),
        ),
        evidence_refs=whole.evidence_refs,
    )


def _model_deviation(request: ModelRequestReport) -> PerformanceDiagnosis:
    return PerformanceDiagnosis(
        _diagnosis_id(request, "model_deviation"),
        request.request_id,
        "model_deviation",
        "not_evaluated",
        "info",
        "kernel",
        request.request_id,
        "模型模式没有运行时观测，因此不评估模型偏差。",
        limitations=("runtime observation is not available in model mode",),
    )


def diagnose_model_report(
    report: ModelPerformanceReport,
    *,
    policy: ModelDiagnosisPolicy | None = None,
) -> ModelPerformanceReport:
    """Attach each diagnosis only to a request that owns the required facts."""

    selected_policy = policy or ModelDiagnosisPolicy()
    diagnoses: list[PerformanceDiagnosis] = []
    by_request: dict[str, list[PerformanceDiagnosis]] = {
        item.request_id: [] for item in report.request_reports
    }

    def add(item: PerformanceDiagnosis) -> None:
        diagnoses.append(item)
        by_request[item.request_id].append(item)

    for request in report.request_reports:
        add(_transfer(request, selected_policy))
        add(_cache(request))
        if request.periodic_regions:
            add(_pipeline(request, selected_policy))
            add(_overlap(request, selected_policy))

    full_native = next(
        (item for item in report.request_reports if item.whole_kernel is not None),
        None,
    )
    primary = full_native or report.request_reports[0]
    add(_cta_load_balance(primary))
    add(_sm_load_balance(primary, selected_policy))
    add(_model_deviation(primary))

    requests = []
    for request in report.request_reports:
        current = by_request[request.request_id]
        requests.append(
            replace(
                request,
                diagnosis_ids=tuple(item.diagnosis_id for item in current),
                limitations=tuple(
                    item
                    for item in request.limitations
                    if item != "performance diagnoses are added in report milestone M3"
                ),
            )
        )
    return ModelPerformanceReport.create(
        schema_version=report.schema_version,
        status=report.status,
        request_reports=tuple(requests),
        diagnoses=tuple(diagnoses),
        diagnosis_policy=selected_policy.snapshot(),
        evidence_inventory=report.evidence_inventory,
        semantic_facts_digest=report.semantic_facts_digest,
        diagnostics=report.diagnostics,
    )


__all__ = ["ModelDiagnosisPolicy", "diagnose_model_report"]
