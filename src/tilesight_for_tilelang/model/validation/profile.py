"""Strict validation for the v0.3 public report/CLI artifact."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import fields, is_dataclass
from enum import Enum
from types import UnionType
from typing import Any, Literal, Union, get_args, get_origin, get_type_hints

import tilesight_for_tilelang.contracts.core as adapter_models
from tilesight_for_tilelang.contracts.results import legacy as public_contracts
from tilesight_for_tilelang.contracts.errors import ArtifactValidationError
from tilesight_for_tilelang.contracts.core import Diagnostic, _FrozenJsonMap
from tilesight_for_tilelang.contracts.results.legacy import (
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
from tilesight_for_tilelang.contracts.results.validation import _report_dataclass_types
from tilesight_for_tilelang.contracts.results.validation import _fail
from tilesight_for_tilelang.contracts.results.validation import _canonicalize
from tilesight_for_tilelang.contracts.results.validation import _derived_status
from tilesight_for_tilelang.contracts.results.validation import _exact_object
from tilesight_for_tilelang.contracts.results.validation import _array
from tilesight_for_tilelang.contracts.results.validation import _string
from tilesight_for_tilelang.contracts.results.validation import _number
from tilesight_for_tilelang.contracts.results.validation import _integer
from tilesight_for_tilelang.contracts.results.validation import _strings
from tilesight_for_tilelang.contracts.results.validation import _pairs
from tilesight_for_tilelang.contracts.results.validation import _decode_diagnostic
from tilesight_for_tilelang.contracts.results.validation import _decode_typed
from tilesight_for_tilelang.contracts.results.validation import _decode_traffic
from tilesight_for_tilelang.contracts.results.validation import _decode_access
from tilesight_for_tilelang.contracts.results.validation import _decode_model_assumptions
from tilesight_for_tilelang.contracts.results.validation import _decode_hierarchy
from tilesight_for_tilelang.contracts.results.validation import _decode_finding
from tilesight_for_tilelang.contracts.results.validation import _decode_shared
from tilesight_for_tilelang.contracts.results.validation import _decode_memory
from tilesight_for_tilelang.contracts.results.validation import _validate_numeric
from tilesight_for_tilelang.contracts.results.validation import require_valid_model_performance_report_payload
from tilesight_for_tilelang.contracts.results.validation import require_valid_numeric_request_result_payload
from tilesight_for_tilelang.contracts.results.validation import require_valid_numeric_request_result
from tilesight_for_tilelang.contracts.results.validation import _STAGE_STATUSES
from tilesight_for_tilelang.contracts.results.validation import _OVERALL_STATUSES
from tilesight_for_tilelang.contracts.results.validation import _REGISTERED
from tilesight_for_tilelang.contracts.results.validation import _validate_envelope
from tilesight_for_tilelang.contracts.results.validation import _require_semantic_shape
from tilesight_for_tilelang.contracts.results.validation import _require_readiness_shape
from tilesight_for_tilelang.contracts.results.validation import _validate_payload_tail


def _validate_payload(payload: dict[str, Any]) -> dict[str, Any]:
    by_name = _validate_envelope(payload)
    semantic_plan = payload.get("semantic_plan")
    semantic_analysis = payload.get("semantic_analysis")
    readiness = payload.get("readiness")
    if _require_semantic_shape(semantic_plan, by_name):
        try:
            from tilesight_for_tilelang.model.codec import decode_analysis_plan_bundle

            decode_analysis_plan_bundle(dict(semantic_plan))
        except Exception as error:
            _fail(
                f"embedded vNext artifact is invalid: {type(error).__name__}: {error}"
            )
    if _require_readiness_shape(semantic_analysis, readiness, by_name):
        try:
            from tilesight_for_tilelang.model.lowering.codec import decode_lowering_contract

            decode_lowering_contract(dict(semantic_analysis))
            decode_lowering_contract(dict(readiness))
        except Exception as error:
            _fail(
                f"embedded readiness artifact is invalid: {type(error).__name__}: {error}"
            )
    return _validate_payload_tail(payload, by_name)


def require_valid_report_payload(value: Any) -> dict[str, Any]:
    payload = _canonicalize(value)
    if not isinstance(payload, dict):
        _fail("report must be an object")
    return _validate_payload(payload)


def require_valid_report(value: Any) -> dict[str, Any]:
    if type(value) is not AdapterProfileReport:
        _fail("public Python result must be exactly AdapterProfileReport")
    return require_valid_report_payload(value)


__all__ = [
    "require_valid_model_performance_report_payload",
    "require_valid_numeric_request_result",
    "require_valid_numeric_request_result_payload",
    "require_valid_report",
    "require_valid_report_payload",
]
