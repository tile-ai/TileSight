"""Structural report validation without embedded model-artifact decoding."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import fields, is_dataclass
from enum import Enum
from types import UnionType
from typing import Any, Literal, Union, get_args, get_origin, get_type_hints

import tilesight_for_tilelang.contracts.core as adapter_models
from . import legacy as public_contracts
from tilesight_for_tilelang.contracts.errors import ArtifactValidationError
from tilesight_for_tilelang.contracts.core import Diagnostic, _FrozenJsonMap
from .legacy import (
    REPORT_SCHEMA_VERSION,
    AdapterProfileReport,
    CacheAccessReport,
    CacheHierarchyReport,
    CacheModelAssumptions,
    CacheProjectionBlockerReport,
    CacheTraversalProvenance,
    CacheUtilizationFinding,
    MemoryTrafficReport,
    ModelPerformanceReport,
    NumericRequestResult,
    RequestMemoryAnalysis,
    SharedMemoryPhaseReport,
)

_STAGE_STATUSES = frozenset({"complete", "partial", "skipped", "failed"})
_OVERALL_STATUSES = frozenset({"complete", "partial", "failed"})


def _report_dataclass_types() -> frozenset[type[Any]]:
    result: set[type[Any]] = set()
    pending = [AdapterProfileReport]
    namespaces = {**vars(adapter_models), **vars(public_contracts)}
    while pending:
        candidate = pending.pop()
        if candidate in result:
            continue
        result.add(candidate)
        annotations = get_type_hints(candidate, globalns=namespaces, localns=namespaces)
        stack = list(annotations.values())
        while stack:
            annotation = stack.pop()
            if isinstance(annotation, type) and is_dataclass(annotation):
                if annotation not in result:
                    pending.append(annotation)
            else:
                stack.extend(get_args(annotation))
    return frozenset(result)


_REGISTERED = _report_dataclass_types()


def _fail(message: str) -> None:
    raise ArtifactValidationError(message, boundary="adapter.report.validate")


def _canonicalize(
    value: Any,
    *,
    path: str = "report",
    active: set[int] | None = None,
) -> Any:
    active = set() if active is None else active
    if isinstance(value, Enum):
        _fail(f"{path} contains an enum")
    if value is None or type(value) in {str, bool, int}:
        return value
    if type(value) is float:
        if not math.isfinite(value):
            _fail(f"{path} contains a non-finite number")
        return value
    value_type = type(value)
    if isinstance(value, Mapping):
        if value_type not in {dict, _FrozenJsonMap}:
            _fail(f"{path} uses an untrusted mapping type {value_type.__name__}")
        kind = "mapping"
    elif value_type in {tuple, list}:
        kind = "sequence"
    elif value_type in _REGISTERED:
        kind = "dataclass"
    else:
        _fail(f"{path} contains unsupported type {value_type.__name__}")
    identity = id(value)
    if identity in active:
        _fail(f"{path} contains a cyclic object graph")
    active.add(identity)
    try:
        if kind == "mapping":
            result: dict[str, Any] = {}
            for key, child in value.items():
                if type(key) is not str:
                    _fail(f"{path} contains a non-string key")
                result[key] = _canonicalize(child, path=f"{path}.{key}", active=active)
            return result
        if kind == "sequence":
            return [
                _canonicalize(child, path=f"{path}[{index}]", active=active)
                for index, child in enumerate(value)
            ]
        return {
            item.name: _canonicalize(
                getattr(value, item.name), path=f"{path}.{item.name}", active=active
            )
            for item in fields(value)
        }
    finally:
        active.remove(identity)


def _derived_status(stages: list[Mapping[str, Any]]) -> str:
    by_name = {item["stage"]: item for item in stages}
    if any(
        by_name.get(name, {}).get("status") == "failed"
        for name in ("request", "entry", "semantic")
    ):
        return "failed"
    requested = tuple(item for item in stages if item.get("requested", True))
    return (
        "partial"
        if any(item.get("status") in {"partial", "failed"} for item in requested)
        else "complete"
    )


def _exact_object(value: Any, owner: type[Any], path: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        _fail(f"{path} must be an object")
    expected = {item.name for item in fields(owner)}
    actual = set(value)
    if actual != expected:
        missing = sorted(expected - actual)
        extra = sorted(actual - expected)
        _fail(f"{path} fields differ: missing={missing}, extra={extra}")
    return value


def _array(value: Any, path: str) -> list[Any]:
    if type(value) is not list:
        _fail(f"{path} must be an array")
    return value


def _string(value: Any, path: str, *, nullable: bool = False) -> str | None:
    if value is None and nullable:
        return None
    if type(value) is not str:
        _fail(f"{path} must be a string")
    return value


def _number(value: Any, path: str, *, nullable: bool = False) -> float | None:
    if value is None and nullable:
        return None
    if type(value) not in {int, float} or not math.isfinite(float(value)):
        _fail(f"{path} must be a finite number")
    return float(value)


def _integer(value: Any, path: str, *, nullable: bool = False) -> int | None:
    if value is None and nullable:
        return None
    if type(value) is not int:
        _fail(f"{path} must be an integer")
    return value


def _strings(value: Any, path: str) -> tuple[str, ...]:
    items = _array(value, path)
    if any(type(item) is not str for item in items):
        _fail(f"{path} must contain only strings")
    return tuple(items)


def _pairs(value: Any, path: str) -> tuple[tuple[str, str], ...]:
    result: list[tuple[str, str]] = []
    for index, item in enumerate(_array(value, path)):
        if (
            type(item) is not list
            or len(item) != 2
            or type(item[0]) is not str
            or type(item[1]) is not str
        ):
            _fail(f"{path}[{index}] must be a pair of strings")
        result.append((item[0], item[1]))
    return tuple(result)


def _decode_diagnostic(value: Any, path: str) -> Diagnostic:
    item = _exact_object(value, Diagnostic, path)
    details = item["details"]
    if type(details) is not dict:
        _fail(f"{path}.details must be an object")
    return Diagnostic(
        code=_string(item["code"], f"{path}.code"),
        severity=_string(item["severity"], f"{path}.severity"),
        message=_string(item["message"], f"{path}.message"),
        source_path=_string(item["source_path"], f"{path}.source_path", nullable=True),
        details=details,
        category=_string(item["category"], f"{path}.category", nullable=True),
        stage=_string(item["stage"], f"{path}.stage", nullable=True),
        suggestion=_string(item["suggestion"], f"{path}.suggestion", nullable=True),
        boundary=_string(item["boundary"], f"{path}.boundary", nullable=True),
    )


def _decode_typed(value: Any, annotation: Any, path: str) -> Any:
    if annotation is Any:
        return value
    origin = get_origin(annotation)
    arguments = get_args(annotation)
    if origin is Literal:
        if value not in arguments or type(value) not in {
            type(item) for item in arguments
        }:
            _fail(f"{path} is not an allowed literal")
        return value
    if origin in {Union, UnionType}:
        failures = []
        for choice in arguments:
            try:
                return _decode_typed(value, choice, path)
            except ArtifactValidationError as error:
                failures.append(str(error))
        _fail(f"{path} does not match any allowed type: {failures[-1]}")
    if origin is tuple:
        items = _array(value, path)
        if len(arguments) == 2 and arguments[1] is Ellipsis:
            return tuple(
                _decode_typed(item, arguments[0], f"{path}[{index}]")
                for index, item in enumerate(items)
            )
        if len(items) != len(arguments):
            _fail(f"{path} has the wrong tuple length")
        return tuple(
            _decode_typed(item, expected, f"{path}[{index}]")
            for index, (item, expected) in enumerate(zip(items, arguments, strict=True))
        )
    if origin is dict:
        if type(value) is not dict:
            _fail(f"{path} must be an object")
        key_type, child_type = arguments
        if key_type is not str or any(type(key) is not str for key in value):
            _fail(f"{path} must use string keys")
        return {
            key: _decode_typed(child, child_type, f"{path}.{key}")
            for key, child in value.items()
        }
    if annotation is type(None):
        if value is not None:
            _fail(f"{path} must be null")
        return None
    if annotation is str:
        return _string(value, path)
    if annotation is int:
        return _integer(value, path)
    if annotation is float:
        return _number(value, path)
    if annotation is bool:
        if type(value) is not bool:
            _fail(f"{path} must be boolean")
        return value
    if annotation is Diagnostic:
        return _decode_diagnostic(value, path)
    if annotation is RequestMemoryAnalysis:
        return _decode_memory(value, path)
    if isinstance(annotation, type) and is_dataclass(annotation):
        item = _exact_object(value, annotation, path)
        namespaces = {**vars(adapter_models), **vars(public_contracts)}
        hints = get_type_hints(annotation, globalns=namespaces, localns=namespaces)
        return annotation(
            **{
                member.name: _decode_typed(
                    item[member.name], hints[member.name], f"{path}.{member.name}"
                )
                for member in fields(annotation)
            }
        )
    _fail(f"{path} uses unsupported annotation {annotation!r}")


def _decode_traffic(value: Any, path: str) -> MemoryTrafficReport:
    item = _exact_object(value, MemoryTrafficReport, path)
    nullable_names = {
        "dirty_created_bytes",
        "dirty_eviction_writeback_bytes",
        "dirty_terminal_flush_bytes",
        "dirty_resident_bytes",
    }
    result = MemoryTrafficReport(
        **{
            member.name: _number(
                item[member.name],
                f"{path}.{member.name}",
                nullable=member.name in nullable_names,
            )
            for member in fields(MemoryTrafficReport)
            if member.init
        }
    )
    for name in ("l2_request_amplification", "ddr_traffic_amplification"):
        encoded = _number(item[name], f"{path}.{name}", nullable=True)
        derived = getattr(result, name)
        if encoded is None or derived is None:
            if encoded is not derived:
                _fail(f"{path}.{name} disagrees with traffic totals")
        elif not math.isclose(encoded, derived, rel_tol=1e-12, abs_tol=1e-15):
            _fail(f"{path}.{name} disagrees with traffic totals")
    return result


def _decode_access(value: Any, path: str) -> CacheAccessReport:
    item = _exact_object(value, CacheAccessReport, path)
    return CacheAccessReport(
        access_name=_string(item["access_name"], f"{path}.access_name"),
        semantic_access_ids=_strings(
            item["semantic_access_ids"], f"{path}.semantic_access_ids"
        ),
        resolved_phase_id=_string(
            item["resolved_phase_id"], f"{path}.resolved_phase_id"
        ),
        semantic_placement=_string(
            item["semantic_placement"], f"{path}.semantic_placement"
        ),
        tilesight_placement=_string(
            item["tilesight_placement"], f"{path}.tilesight_placement"
        ),
        modeled_occurrence_scope=_string(
            item["modeled_occurrence_scope"], f"{path}.modeled_occurrence_scope"
        ),
        request_count=_number(item["request_count"], f"{path}.request_count"),
        l1_5_hit_rate=_number(item["l1_5_hit_rate"], f"{path}.l1_5_hit_rate"),
        l2_served_rate=_number(item["l2_served_rate"], f"{path}.l2_served_rate"),
        l2_hit_rate_of_l1_5_misses=_number(
            item["l2_hit_rate_of_l1_5_misses"],
            f"{path}.l2_hit_rate_of_l1_5_misses",
        ),
        ddr_miss_rate=_number(item["ddr_miss_rate"], f"{path}.ddr_miss_rate"),
        traffic=_decode_traffic(item["traffic"], f"{path}.traffic"),
    )


def _decode_model_assumptions(value: Any, path: str) -> CacheModelAssumptions:
    item = _exact_object(value, CacheModelAssumptions, path)
    return CacheModelAssumptions(
        model_revision=_string(item["model_revision"], f"{path}.model_revision"),
        backend=_string(item["backend"], f"{path}.backend"),
        distance_unit=_string(item["distance_unit"], f"{path}.distance_unit"),
        reuse_unit_bytes=_number(item["reuse_unit_bytes"], f"{path}.reuse_unit_bytes"),
        reuse_unit_policy=_string(
            item["reuse_unit_policy"], f"{path}.reuse_unit_policy"
        ),
        l2_associativity=_integer(item["l2_associativity"], f"{path}.l2_associativity"),
        l2_cacheline_bytes=_integer(
            item["l2_cacheline_bytes"], f"{path}.l2_cacheline_bytes"
        ),
        field_sources=_pairs(item["field_sources"], f"{path}.field_sources"),
    )


def _decode_hierarchy(value: Any, path: str) -> CacheHierarchyReport:
    item = _exact_object(value, CacheHierarchyReport, path)
    _exact_object(
        item["traversal_provenance"], CacheTraversalProvenance,
        f"{path}.traversal_provenance",
    )
    return CacheHierarchyReport(
        evidence_digest=_string(item["evidence_digest"], f"{path}.evidence_digest"),
        schema_version=_string(item["schema_version"], f"{path}.schema_version"),
        request_digest=_string(item["request_digest"], f"{path}.request_digest"),
        cache_problem_digest=_string(
            item["cache_problem_digest"], f"{path}.cache_problem_digest"
        ),
        tilesight_revision=_string(
            item["tilesight_revision"], f"{path}.tilesight_revision"
        ),
        status=_string(item["status"], f"{path}.status"),
        aggregate_l1_5_hit_rate=_number(
            item["aggregate_l1_5_hit_rate"], f"{path}.aggregate_l1_5_hit_rate"
        ),
        aggregate_l2_hit_rate_of_l1_5_misses=_number(
            item["aggregate_l2_hit_rate_of_l1_5_misses"],
            f"{path}.aggregate_l2_hit_rate_of_l1_5_misses",
        ),
        aggregate_ddr_miss_rate=_number(
            item["aggregate_ddr_miss_rate"], f"{path}.aggregate_ddr_miss_rate"
        ),
        traffic=_decode_traffic(item["traffic"], f"{path}.traffic"),
        accesses=tuple(
            _decode_access(access, f"{path}.accesses[{index}]")
            for index, access in enumerate(_array(item["accesses"], f"{path}.accesses"))
        ),
        model_assumptions=_decode_model_assumptions(
            item["model_assumptions"], f"{path}.model_assumptions"
        ),
        traversal_provenance=CacheTraversalProvenance(
            kind=_string(
                item["traversal_provenance"]["kind"],
                f"{path}.traversal_provenance.kind",
            ),
            source=_string(
                item["traversal_provenance"]["source"],
                f"{path}.traversal_provenance.source",
            ),
            sm_count=_integer(
                item["traversal_provenance"]["sm_count"],
                f"{path}.traversal_provenance.sm_count",
            ),
            row_panel=_integer(
                item["traversal_provenance"]["row_panel"],
                f"{path}.traversal_provenance.row_panel",
                nullable=True,
            ),
            wave_size=_integer(
                item["traversal_provenance"]["wave_size"],
                f"{path}.traversal_provenance.wave_size",
                nullable=True,
            ),
        ),
        assumptions=_strings(item["assumptions"], f"{path}.assumptions"),
        diagnostics=tuple(
            _decode_diagnostic(diagnostic, f"{path}.diagnostics[{index}]")
            for index, diagnostic in enumerate(
                _array(item["diagnostics"], f"{path}.diagnostics")
            )
        ),
    )


def _decode_finding(value: Any, path: str) -> CacheUtilizationFinding:
    item = _exact_object(value, CacheUtilizationFinding, path)
    return CacheUtilizationFinding(
        evidence_digest=_string(
            item["evidence_digest"], f"{path}.evidence_digest", nullable=True
        ),
        access_name=_string(item["access_name"], f"{path}.access_name", nullable=True),
        l2_hit_rate_threshold=_number(
            item["l2_hit_rate_threshold"], f"{path}.l2_hit_rate_threshold"
        ),
        observed_l2_hit_rate=_number(
            item["observed_l2_hit_rate"], f"{path}.observed_l2_hit_rate", nullable=True
        ),
        l2_request_bytes=_number(
            item["l2_request_bytes"], f"{path}.l2_request_bytes", nullable=True
        ),
        outcome=_string(item["outcome"], f"{path}.outcome"),
    )


def _decode_shared(value: Any, path: str) -> SharedMemoryPhaseReport:
    item = _exact_object(value, SharedMemoryPhaseReport, path)
    limiting = item["limits_phase_latency"]
    if type(limiting) is not bool:
        _fail(f"{path}.limits_phase_latency must be boolean")
    return SharedMemoryPhaseReport(
        tilesight_phase_id=_string(
            item["tilesight_phase_id"], f"{path}.tilesight_phase_id"
        ),
        semantic_operation_ids=_strings(
            item["semantic_operation_ids"], f"{path}.semantic_operation_ids"
        ),
        read_bytes_per_occurrence=_number(
            item["read_bytes_per_occurrence"], f"{path}.read_bytes_per_occurrence"
        ),
        write_bytes_per_occurrence=_number(
            item["write_bytes_per_occurrence"], f"{path}.write_bytes_per_occurrence"
        ),
        service_time_s_min=_number(
            item["service_time_s_min"], f"{path}.service_time_s_min"
        ),
        service_time_s_max=_number(
            item["service_time_s_max"], f"{path}.service_time_s_max"
        ),
        limits_phase_latency=limiting,
        evidence_digest=_string(item["evidence_digest"], f"{path}.evidence_digest"),
        bank_conflict_policy=_string(
            item["bank_conflict_policy"], f"{path}.bank_conflict_policy"
        ),
    )


def _decode_memory(value: Any, path: str) -> RequestMemoryAnalysis:
    item = _exact_object(value, RequestMemoryAnalysis, path)
    used_for_latency = item["used_for_latency"]
    if type(used_for_latency) is not bool:
        _fail(f"{path}.used_for_latency must be boolean")
    return RequestMemoryAnalysis(
        request_id=_string(item["request_id"], f"{path}.request_id"),
        status=_string(item["status"], f"{path}.status"),
        used_for_latency=used_for_latency,
        hierarchy=tuple(
            _decode_hierarchy(hierarchy, f"{path}.hierarchy[{index}]")
            for index, hierarchy in enumerate(
                _array(item["hierarchy"], f"{path}.hierarchy")
            )
        ),
        phase_bindings=_pairs(item["phase_bindings"], f"{path}.phase_bindings"),
        cache_findings=tuple(
            _decode_finding(finding, f"{path}.cache_findings[{index}]")
            for index, finding in enumerate(
                _array(item["cache_findings"], f"{path}.cache_findings")
            )
        ),
        shared_memory_phases=tuple(
            _decode_shared(shared, f"{path}.shared_memory_phases[{index}]")
            for index, shared in enumerate(
                _array(item["shared_memory_phases"], f"{path}.shared_memory_phases")
            )
        ),
        semantic_shared_bytes_per_cta=_integer(
            item["semantic_shared_bytes_per_cta"],
            f"{path}.semantic_shared_bytes_per_cta",
            nullable=True,
        ),
        compiled_static_smem_bytes_per_cta=_integer(
            item["compiled_static_smem_bytes_per_cta"],
            f"{path}.compiled_static_smem_bytes_per_cta",
            nullable=True,
        ),
        compiled_dynamic_smem_bytes_per_cta=_integer(
            item["compiled_dynamic_smem_bytes_per_cta"],
            f"{path}.compiled_dynamic_smem_bytes_per_cta",
            nullable=True,
        ),
        capacity_bytes_per_sm=_integer(
            item["capacity_bytes_per_sm"],
            f"{path}.capacity_bytes_per_sm",
            nullable=True,
        ),
        smem_allocation_basis=_string(
            item["smem_allocation_basis"], f"{path}.smem_allocation_basis"
        ),
        smem_only_resident_ctas_per_sm_limit=_integer(
            item["smem_only_resident_ctas_per_sm_limit"],
            f"{path}.smem_only_resident_ctas_per_sm_limit",
            nullable=True,
        ),
        reason_code=_string(item["reason_code"], f"{path}.reason_code", nullable=True),
        reason=_string(item["reason"], f"{path}.reason", nullable=True),
        assumptions=_strings(item["assumptions"], f"{path}.assumptions"),
        blockers=tuple(
            CacheProjectionBlockerReport(
                region_id=_string(
                    blocker["region_id"], f"{path}.blockers[{index}].region_id"
                ),
                code=_string(blocker["code"], f"{path}.blockers[{index}].code"),
                message=_string(
                    blocker["message"], f"{path}.blockers[{index}].message"
                ),
                uncovered_access_ids=_strings(
                    blocker["uncovered_access_ids"],
                    f"{path}.blockers[{index}].uncovered_access_ids",
                ),
            )
            for index, blocker in enumerate(
                _array(item["blockers"], f"{path}.blockers")
            )
        ),
    )


def _validate_numeric(result: Mapping[str, Any], index: int) -> None:
    if type(result.get("request_id")) is not str or not result["request_id"]:
        _fail(f"numeric result {index} request_id must be non-empty")
    if result.get("request_scope") not in {"periodic_dag", "full_native"}:
        _fail(f"numeric result {index} has unknown request scope")
    if result.get("overall_status") not in _OVERALL_STATUSES:
        _fail(f"numeric result {index} has invalid overall status")
    scope = result.get("executable_scope")
    periodic = result.get("periodic")
    native = result.get("native")
    numeric_scope = result.get("numeric_scope")
    if not isinstance(periodic, list):
        _fail(f"numeric result {index} periodic must be an array")
    if scope == "periodic":
        if not periodic or native is not None or not isinstance(numeric_scope, str):
            _fail(f"numeric result {index} has inconsistent periodic payload")
    elif scope == "full_native":
        if (
            periodic
            or not isinstance(native, Mapping)
            or not isinstance(numeric_scope, str)
        ):
            _fail(f"numeric result {index} has inconsistent native payload")
    elif scope == "none":
        if periodic or native is not None or numeric_scope is not None:
            _fail(f"numeric result {index} has payload without executable scope")
    else:
        _fail(f"numeric result {index} has unknown executable scope")
    for name in ("phase_cost_count", "context_count"):
        if type(result.get(name)) is not int or result[name] < 0:
            _fail(f"numeric result {index} {name} must be non-negative")
    for estimate in periodic:
        if not isinstance(estimate, Mapping):
            _fail(f"numeric result {index} has a non-object periodic estimate")
        for name in (
            "selected_ii_s",
            "best_ii_s",
            "worst_ii_s",
            "resource_ii_s",
            "recurrence_ii_s",
            "credit_ii_s",
        ):
            value = estimate.get(name)
            if (
                type(value) not in {int, float}
                or not math.isfinite(float(value))
                or value < 0
            ):
                _fail(f"numeric result {index} has invalid {name}")
    if isinstance(native, Mapping):
        for name in ("kernel_body_s", "total_s", "per_work_unit_s"):
            value = native.get(name)
            if (
                type(value) not in {int, float}
                or not math.isfinite(float(value))
                or value < 0
            ):
                _fail(f"numeric result {index} has invalid {name}")
    memory = result.get("memory_analysis")
    try:
        decoded_memory = _decode_memory(
            memory, f"numeric_results[{index}].memory_analysis"
        )
    except ArtifactValidationError:
        raise
    except (TypeError, ValueError, KeyError, StopIteration) as error:
        _fail(
            f"numeric result {index} memory analysis is invalid: "
            f"{type(error).__name__}: {error}"
        )
    if decoded_memory.request_id != result.get("request_id"):
        _fail(f"numeric result {index} memory request identity differs")


def _validate_envelope(payload: dict[str, Any]) -> dict[str, Mapping[str, Any]]:
    _exact_object(payload, AdapterProfileReport, "report")
    if payload.get("schema_version") != REPORT_SCHEMA_VERSION:
        _fail(
            f"unsupported report schema {payload.get('schema_version')!r}; "
            f"expected {REPORT_SCHEMA_VERSION!r}"
        )
    stages = payload.get("stages")
    if not isinstance(stages, list):
        _fail("report stages must be an array")
    names: list[str] = []
    for index, stage in enumerate(stages):
        if not isinstance(stage, Mapping):
            _fail(f"stage {index} must be an object")
        name = stage.get("stage")
        status = stage.get("status")
        if type(name) is not str or not name:
            _fail(f"stage {index} has no valid name")
        if status not in _STAGE_STATUSES:
            _fail(f"stage {name!r} has invalid status")
        if type(stage.get("requested", True)) is not bool:
            _fail(f"stage {name!r} requested must be boolean")
        if not stage.get("requested", True) and status not in {"skipped", "complete"}:
            _fail(f"unrequested stage {name!r} has invalid status")
        names.append(name)
    if len(names) != len(set(names)):
        _fail("report stage names must be unique")
    overall = payload.get("overall_status")
    if overall not in _OVERALL_STATUSES:
        _fail("report overall status is invalid")
    derived = _derived_status(stages)
    if overall != derived:
        _fail(f"overall status {overall!r} differs from stages ({derived!r})")
    return {item["stage"]: item for item in stages}


def _require_semantic_shape(
    semantic_plan: Any, by_name: Mapping[str, Mapping[str, Any]]
) -> bool:
    if by_name.get("semantic", {}).get("status") == "complete":
        if not isinstance(semantic_plan, Mapping):
            _fail("complete semantic stage requires a semantic plan")
        return True
    return False


def _require_readiness_shape(
    semantic_analysis: Any, readiness: Any,
    by_name: Mapping[str, Mapping[str, Any]],
) -> bool:
    if by_name.get("readiness", {}).get("status") in {"complete", "partial"}:
        if not all(
            isinstance(item, Mapping) for item in (semantic_analysis, readiness)
        ):
            _fail(
                "completed readiness boundary requires analysis and readiness reports"
            )
        return True
    return False


def _validate_payload_tail(
    payload: dict[str, Any], by_name: Mapping[str, Mapping[str, Any]]
) -> dict[str, Any]:
    numeric = payload.get("numeric_results")
    if not isinstance(numeric, list):
        _fail("numeric_results must be an array")
    for index, result in enumerate(numeric):
        if not isinstance(result, Mapping):
            _fail(f"numeric result {index} must be an object")
        _validate_numeric(result, index)
    if by_name.get("model", {}).get("status") == "complete" and not numeric:
        _fail("complete model stage requires a numeric result")
    model_payload = payload.get("model_performance")
    decoded_model = None
    if model_payload is not None:
        try:
            decoded_model = _decode_typed(
                model_payload, ModelPerformanceReport, "model_performance"
            )
        except ArtifactValidationError:
            raise
        except (TypeError, ValueError, KeyError) as error:
            _fail(
                f"model performance report is invalid: {type(error).__name__}: {error}"
            )
    report_stage = by_name.get("model_report")
    if report_stage is None:
        if decoded_model is not None:
            _fail("model performance report requires a model_report stage")
    else:
        requested = report_stage.get("requested", True)
        status = report_stage.get("status")
        if not requested:
            if status != "skipped" or decoded_model is not None:
                _fail("unrequested model_report stage must be skipped and empty")
        elif status in {"complete", "partial"}:
            if numeric and decoded_model is None:
                _fail("model_report stage with numeric results requires a report")
            if decoded_model is not None and decoded_model.status != status:
                _fail("model report status differs from its stage")
        elif status == "failed" and decoded_model is not None:
            _fail("failed model_report stage cannot carry a report")
    if decoded_model is not None:
        numeric_by_id = {item["request_id"]: item for item in numeric}
        model_ids = tuple(item.request_id for item in decoded_model.request_reports)
        if set(model_ids) != set(numeric_by_id) or len(model_ids) != len(numeric_by_id):
            _fail("numeric and model report requests differ")
        for request in decoded_model.request_reports:
            item = numeric_by_id[request.request_id]
            expected_memory = _decode_memory(
                item["memory_analysis"],
                f"numeric_results[{request.request_id}].memory_analysis",
            )
            if (
                request.request_scope != item["request_scope"]
                or request.executable_scope != item["executable_scope"]
                or request.numeric_scope != item["numeric_scope"]
                or request.status != item["overall_status"]
                or request.error_code != item["error_code"]
                or request.memory != expected_memory
            ):
                _fail("model request differs from its numeric result")
    return payload


def _validate_payload_structure(payload: dict[str, Any]) -> dict[str, Any]:
    by_name = _validate_envelope(payload)
    semantic_plan = payload.get("semantic_plan")
    semantic_analysis = payload.get("semantic_analysis")
    readiness = payload.get("readiness")
    _require_semantic_shape(semantic_plan, by_name)
    _require_readiness_shape(semantic_analysis, readiness, by_name)
    return _validate_payload_tail(payload, by_name)


def require_structural_report_payload(value: Any) -> dict[str, Any]:
    """Validate report fields and shapes; do not decode embedded model artifacts."""
    payload = _canonicalize(value)
    if not isinstance(payload, dict):
        _fail("report must be an object")
    return _validate_payload_structure(payload)

def require_structural_report(value: Any) -> dict[str, Any]:
    if type(value) is not AdapterProfileReport:
        _fail("public Python result must be exactly AdapterProfileReport")
    return require_structural_report_payload(value)

def require_valid_model_performance_report_payload(value: Any) -> dict[str, Any]:
    """Validate a standalone model-report payload captured by a scan tool."""

    payload = _canonicalize(value, path="model_performance")
    if not isinstance(payload, dict):
        _fail("model performance report must be an object")
    try:
        _decode_typed(payload, ModelPerformanceReport, "model_performance")
    except ArtifactValidationError:
        raise
    except (TypeError, ValueError, KeyError) as error:
        _fail(
            "model performance report is invalid: "
            f"{type(error).__name__}: {error}"
        )
    return payload

def require_valid_numeric_request_result_payload(value: Any) -> dict[str, Any]:
    """Validate one durable numeric-request payload independently of a report."""

    payload = _canonicalize(value, path="numeric_request_result")
    if not isinstance(payload, dict):
        _fail("numeric request result must be an object")
    _validate_numeric(payload, 0)
    return payload

def require_valid_numeric_request_result(value: Any) -> dict[str, Any]:
    if type(value) is not NumericRequestResult:
        _fail("numeric Python result must be exactly NumericRequestResult")
    return require_valid_numeric_request_result_payload(value)


__all__ = ['require_structural_report_payload', 'require_structural_report', 'require_valid_model_performance_report_payload', 'require_valid_numeric_request_result_payload', 'require_valid_numeric_request_result']
