"""Strict vNext bundle codec with complete model postconditions."""
from __future__ import annotations

from collections.abc import Mapping
from typing import Any
from tilesight_for_tilelang.contracts.codec.vnext import MAP_TAG, TYPE_TAG, _decode, _encode, _type_registry
from tilesight_for_tilelang.contracts.schema.bundle import AnalysisPlanBundle
from tilesight_for_tilelang.model.validation import require_valid_vnext_bundle


def encode_analysis_plan_bundle(bundle: AnalysisPlanBundle) -> dict[str, Any]:
    """Validate and encode a bundle with explicit type tags and facts digest."""

    if type(bundle) is not AnalysisPlanBundle:
        raise TypeError("vNext JSON root must be exactly AnalysisPlanBundle")
    require_valid_vnext_bundle(bundle)
    encoded = _encode(bundle)
    if not isinstance(encoded, dict):  # pragma: no cover - root contract guard
        raise TypeError("analysis plan bundle did not encode to an object")
    return encoded


def decode_analysis_plan_bundle(
    payload: Mapping[str, Any],
    *,
    validate: bool = True,
) -> AnalysisPlanBundle:
    """Decode tagged JSON and enforce all Phase 0 postconditions by default."""

    if type(payload) is not dict:
        raise TypeError("vNext JSON payload must be a plain dict")
    bundle = _decode(payload, _type_registry())
    if type(bundle) is not AnalysisPlanBundle:
        raise TypeError("vNext JSON root must be exactly AnalysisPlanBundle")
    if validate:
        require_valid_vnext_bundle(bundle)
    return bundle

__all__ = ["decode_analysis_plan_bundle", "encode_analysis_plan_bundle"]
