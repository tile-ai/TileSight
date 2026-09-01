"""Targeted pytest probe for Stage-R2 semantic facts.

This is a gate harness, not a scan-time repair path. It intercepts the first
real TileOps kernel boundary selected by each requested test, materializes that
kernel through the frozen R1 provider, and records R2 literal/call facts without
executing the kernel.
"""

from __future__ import annotations

import dataclasses
import json
import math
import os
from pathlib import Path
from typing import Any

import pytest

from tilesight_for_tilelang._tileops.entry_provider import (
    SUPPORTED_TILEOPS_REVISION,
    TileOpsEntryProviderV1,
)
from tilesight_for_tilelang.semantic_literals import literal_runtime_value
from tilesight_for_tilelang.vnext_api import analyze_semantic_primfunc_vnext
from tilesight_for_tilelang.vnext_schema import FloatLiteralFact

_RECORDS: list[dict[str, Any]] = []
_CURRENT_TEST: str | None = None
_ORIGINAL_KERNEL_CALL = None


class _SemanticBoundaryCaptured(Exception):
    pass


def _type_id(value: Any) -> str:
    return f"{type(value).__module__}.{type(value).__qualname__}"


def _float_literals(semantic: Any) -> tuple[FloatLiteralFact, ...]:
    values: list[object] = [item.literal for item in semantic.expressions]
    values.extend(item.literal for item in semantic.annotations)
    values.extend(
        argument.literal
        for operation in semantic.operations
        if operation.primitive_payload is not None
        for argument in operation.primitive_payload.arguments
    )
    return tuple(item for item in values if isinstance(item, FloatLiteralFact))


def _runtime_category(value: float) -> str:
    if math.isnan(value):
        return "nan"
    if math.isinf(value):
        return "negative_infinity" if value < 0 else "positive_infinity"
    return "finite"


def pytest_configure(config: pytest.Config) -> None:
    global _ORIGINAL_KERNEL_CALL

    from tileops.kernels.kernel_base import Kernel

    revision = os.environ.get(
        "TILESIGHT_TILEOPS_REVISION", SUPPORTED_TILEOPS_REVISION
    )
    provider = TileOpsEntryProviderV1(tileops_revision=revision)
    _ORIGINAL_KERNEL_CALL = Kernel.__call__

    def capture_kernel_call(self, *args, **kwargs):
        resolution = provider.resolve(
            self,
            call_args=args,
            call_kwargs=kwargs,
            discovering_op=None,
            launch_group_id=f"r2:{_CURRENT_TEST}",
        )
        candidates = []
        for candidate in resolution.candidates:
            if candidate.prim_func is None:
                continue
            _snapshot, _census, bundle = analyze_semantic_primfunc_vnext(
                candidate.prim_func,
                kernel_id=candidate.concrete_specialization_id,
                target_arch="sm_90a",
                specialization=dict(candidate.builder_kwargs),
            )
            literals = _float_literals(bundle.semantic)
            candidates.append(
                {
                    "concrete_specialization_id": candidate.concrete_specialization_id,
                    "coverage_state": bundle.semantic.coverage_state,
                    "float_literals": [
                        dataclasses.asdict(item) for item in literals
                    ],
                    "float_runtime_categories": [
                        _runtime_category(value)
                        for item in literals
                        for value in (literal_runtime_value(item, require_exact=False),)
                    ],
                    "call_count": len(bundle.semantic.calls),
                    "opaque_call_count": sum(
                        item.resolution == "opaque" for item in bundle.semantic.calls
                    ),
                    "opaque_call_identities": sorted(
                        {
                            item.callee_identity
                            for item in bundle.semantic.calls
                            if item.resolution == "opaque"
                        }
                    ),
                    "call_surfaces": sorted(
                        {
                            item.call_surface_id
                            for item in bundle.semantic.calls
                            if item.call_surface_id is not None
                        }
                    ),
                    "effect_sets": sorted(
                        {item.effect_set for item in bundle.semantic.calls}
                    ),
                    "diagnostic_codes": sorted(
                        {item.code for item in bundle.semantic.diagnostics}
                    ),
                }
            )
        _RECORDS.append(
            {
                "test_id": _CURRENT_TEST,
                "kernel_class": _type_id(self),
                "entry_status": resolution.status,
                "candidate_count": len(resolution.candidates),
                "candidates": candidates,
                "entry_diagnostic_codes": [
                    item.code for item in resolution.diagnostics
                ],
            }
        )
        raise _SemanticBoundaryCaptured()

    Kernel.__call__ = capture_kernel_call


def pytest_unconfigure(config: pytest.Config) -> None:
    from tileops.kernels.kernel_base import Kernel

    if _ORIGINAL_KERNEL_CALL is not None:
        Kernel.__call__ = _ORIGINAL_KERNEL_CALL


def pytest_runtest_setup(item: pytest.Item) -> None:
    global _CURRENT_TEST
    _CURRENT_TEST = item.nodeid


@pytest.hookimpl(hookwrapper=True, tryfirst=True)
def pytest_runtest_call(item: pytest.Item):
    outcome = yield
    excinfo = outcome.excinfo
    error = None if excinfo is None else (
        excinfo.value if hasattr(excinfo, "value") else excinfo[1]
    )
    if isinstance(error, _SemanticBoundaryCaptured):
        outcome.force_result(None)


def pytest_sessionfinish(session: pytest.Session, exitstatus: int) -> None:
    output = os.environ.get("TILESIGHT_TILEOPS_SEMANTIC_R2_CAPTURE")
    if output is None:
        return
    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": "tileops-semantic-r2-observation/v1",
        "pytest_exitstatus": int(exitstatus),
        "record_count": len(_RECORDS),
        "records": _RECORDS,
    }
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
