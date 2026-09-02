"""Capture the frozen Stage-F repair set through the official entry provider.

The plugin stops at the first TileOps ``Kernel.__call__`` boundary.  It never
executes a kernel and never repairs a row by class name: the class inventory is
only the Stage-0 denominator, while materialization is delegated to the
versioned ``TileOpsEntryProviderV1`` and semantic facts use the production
adapter path.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

import pytest

from tilesight_for_tilelang._tileops.entry_provider import (
    SUPPORTED_TILEOPS_REVISION,
    TileOpsEntryProviderV1,
    encode_entry_resolution,
)
from tilesight_for_tilelang.contracts import content_digest

_RECORDS: list[dict[str, Any]] = []
_CURRENT_TEST: str | None = None
_ORIGINAL_KERNEL_CALL = None


class _StageFBoundaryCaptured(Exception):
    pass


def _type_id(value: Any) -> str:
    return f"{type(value).__module__}.{type(value).__qualname__}"


def _pending_contract() -> tuple[str, dict[str, dict[str, Any]]]:
    path = os.environ.get("TILESIGHT_TILEOPS_STAGEF_BASELINE")
    if path is None:
        raise RuntimeError("Stage-F capture requires its Stage-0 baseline")
    envelope = json.loads(Path(path).read_text(encoding="utf-8"))
    payload = envelope.get("payload")
    if not isinstance(payload, dict):
        raise TypeError("Stage-F Stage-0 baseline has no payload")
    digest = content_digest(payload)
    if envelope.get("payload_digest") != digest:
        raise ValueError("Stage-F Stage-0 baseline digest is stale")
    failures = payload.get("adapter_hard_failures")
    if not isinstance(failures, list) or len(failures) != 13:
        raise ValueError("Stage-F requires the frozen 13-failure denominator")
    failures_by_class = {
        item["attempt"]["kernel_class"]: item["attempt"] for item in failures
    }
    if len(failures_by_class) != 13:
        raise ValueError("Stage-F pending classes are not unique")
    capture_path = os.environ.get("TILESIGHT_TILEOPS_STAGEF_SOURCE_CAPTURE")
    if capture_path is None:
        raise RuntimeError("Stage-F capture requires its Stage-0 source capture")
    capture = json.loads(Path(capture_path).read_text(encoding="utf-8"))
    frozen = {}
    for row in capture.get("records", ()):
        selected = row.get("selected_kernel", {})
        kernel_class = selected.get("kernel_class")
        if kernel_class not in failures_by_class:
            continue
        specialization = selected.get("kernel_config")
        if not isinstance(specialization, dict):
            raise TypeError("Stage-F source row has no frozen kernel config")
        attempt = failures_by_class[kernel_class]
        if content_digest(specialization) != attempt["specialization_digest"]:
            raise ValueError("Stage-F source config does not match frozen attempt")
        if kernel_class in frozen:
            raise ValueError("Stage-F source capture repeats a pending class")
        frozen[kernel_class] = {
            "attempt_digest": content_digest(
                {
                    "schema_version": "tileops-coverage-identity/v2",
                    **attempt,
                }
            ),
            "source_test_id": row["test_id"],
            "specialization": specialization,
            "evidence_digest": content_digest(
                {
                    "attempt": attempt,
                    "source_test_id": row["test_id"],
                    "specialization": specialization,
                }
            ),
        }
    if set(frozen) != set(failures_by_class):
        raise ValueError("Stage-F source capture does not cover R_F_pending")
    return digest, frozen


def _profile_candidate(candidate: Any, kernel_class: str) -> dict[str, Any]:
    from tileops_scan_pytest_plugin import (
        _json_value,
        _semantic_access_audit,
        _stage0_semantic_universe,
    )

    from tilesight_for_tilelang import profile_tilelang_kernel
    from tilesight_for_tilelang.report_validation import require_valid_report

    if candidate.prim_func is None:
        raise ValueError("Stage-F provider candidate has no materialized PrimFunc")
    script = candidate.prim_func.script()
    report = profile_tilelang_kernel(
        candidate.prim_func,
        gpu="h200",
        ir_only=True,
        specialization=dict(candidate.builder_kwargs),
        kernel_id=kernel_class,
    )
    require_valid_report(report)
    return {
        "entry_id": candidate.entry_id,
        "concrete_specialization_id": candidate.concrete_specialization_id,
        "source_surface_id": candidate.source_surface_id,
        "builder_kwargs": _json_value(dict(candidate.builder_kwargs)),
        "primfunc_symbol": str(candidate.prim_func.attrs.get("global_symbol", "main")),
        "primfunc_digest": hashlib.sha256(script.encode("utf-8")).hexdigest(),
        "overall_status": report.overall_status,
        "semantic_universe": _stage0_semantic_universe(
            report.semantic_plan, report.readiness
        ),
        "semantic_access_audit": _semantic_access_audit(report.semantic_plan),
        "readiness": _json_value(report.readiness),
        "stages": [
            {
                "stage": stage.stage,
                "status": stage.status,
                "diagnostics": [
                    {
                        "code": item.code,
                        "boundary": item.boundary,
                        "message": item.message,
                        "details": _json_value(item.details),
                    }
                    for item in stage.diagnostics
                ],
            }
            for stage in report.stages
        ],
    }


def pytest_configure(config: pytest.Config) -> None:
    global _ORIGINAL_KERNEL_CALL

    from tileops.kernels.kernel_base import Kernel

    baseline_digest, frozen_attempts = _pending_contract()
    revision = os.environ.get("TILESIGHT_TILEOPS_REVISION", SUPPORTED_TILEOPS_REVISION)
    provider = TileOpsEntryProviderV1(tileops_revision=revision)
    _ORIGINAL_KERNEL_CALL = Kernel.__call__

    def capture_kernel_call(self, *args, **kwargs):
        kernel_class = _type_id(self)
        if kernel_class not in frozen_attempts:
            raise RuntimeError(
                f"Stage-F selected test reached non-pending kernel {kernel_class}"
            )
        resolution = provider.resolve(
            self,
            call_args=args,
            call_kwargs=kwargs,
            discovering_op=None,
            launch_group_id=f"stagef:{_CURRENT_TEST}",
        )
        candidates = []
        profile_error = None
        try:
            candidates = [
                _profile_candidate(candidate, kernel_class)
                for candidate in resolution.candidates
            ]
        except (KeyboardInterrupt, SystemExit):
            raise
        except Exception as error:  # noqa: BLE001 - typed capture evidence
            profile_error = {
                "exception_type": type(error).__name__,
                "exception_message": str(error),
            }
        _RECORDS.append(
            {
                "test_id": _CURRENT_TEST,
                "kernel_class": kernel_class,
                "source_stage0_payload_digest": baseline_digest,
                "frozen_attempt": frozen_attempts[kernel_class],
                "entry_resolution": encode_entry_resolution(resolution),
                "candidate_profiles": candidates,
                "profile_error": profile_error,
            }
        )
        raise _StageFBoundaryCaptured()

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
    error = (
        None
        if excinfo is None
        else (excinfo.value if hasattr(excinfo, "value") else excinfo[1])
    )
    if isinstance(error, _StageFBoundaryCaptured):
        outcome.force_result(None)


def pytest_sessionfinish(session: pytest.Session, exitstatus: int) -> None:
    output = os.environ.get("TILESIGHT_TILEOPS_STAGEF_CAPTURE")
    if output is None:
        return
    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": "tileops-latency-stagef-capture/v3",
        "python_hash_seed": os.environ.get("PYTHONHASHSEED"),
        "pytest_exitstatus": int(exitstatus),
        "record_count": len(_RECORDS),
        "records": sorted(_RECORDS, key=lambda item: item["kernel_class"]),
    }
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
