"""Capture full semantic facts for the Stage-B compiled-kernel universe.

Each selected official TileOps test is stopped at its first expected
``Kernel.__call__`` boundary.  The production entry provider materializes the
same compiled PrimFunc frozen by Stage 0/F, then the adapter runs in IR-only
mode.  No CUDA kernel is launched.
"""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Mapping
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


class _StageBBoundaryCaptured(Exception):
    pass


def _load(path: str) -> dict[str, Any]:
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError(f"{path}: expected a JSON object")
    return value


def _json_value(value: Any) -> Any:
    from tileops_scan_pytest_plugin import _json_value as stage0_json_value

    return stage0_json_value(value)


def _capture_contract() -> tuple[str, str, dict[str, dict[str, Any]]]:
    stage0_path = os.environ.get("TILESIGHT_TILEOPS_STAGEB_STAGE0")
    stagef_path = os.environ.get("TILESIGHT_TILEOPS_STAGEB_STAGEF")
    selection_path = os.environ.get("TILESIGHT_TILEOPS_STAGEB_SELECTION")
    if stage0_path is None or stagef_path is None or selection_path is None:
        raise RuntimeError("Stage-B capture contract environment is incomplete")
    stage0_envelope = _load(stage0_path)
    stagef_envelope = _load(stagef_path)
    selection = _load(selection_path)
    stage0_payload = stage0_envelope.get("payload")
    stagef_payload = stagef_envelope.get("payload")
    if not isinstance(stage0_payload, dict) or not isinstance(stagef_payload, dict):
        raise TypeError("Stage-B upstream manifest has no payload")
    stage0_digest = content_digest(stage0_payload)
    stagef_digest = content_digest(stagef_payload)
    if stage0_envelope.get("payload_digest") != stage0_digest:
        raise ValueError("Stage-B Stage-0 payload digest is stale")
    if stagef_envelope.get("payload_digest") != stagef_digest:
        raise ValueError("Stage-B Stage-F payload digest is stale")
    if selection.get("schema_version") != "tileops-latency-stageb-selection/v1":
        raise ValueError("Stage-B selection uses a foreign schema")
    if (
        selection.get("source_stage0_payload_digest") != stage0_digest
        or selection.get("source_stagef_payload_digest") != stagef_digest
    ):
        raise ValueError("Stage-B selection is bound to another upstream universe")
    records = selection.get("records")
    if not isinstance(records, list) or not records:
        raise ValueError("Stage-B selection is empty")
    by_test: dict[str, dict[str, Any]] = {}
    for record in records:
        if not isinstance(record, dict):
            raise TypeError("Stage-B selection record is not an object")
        test_id = record.get("test_id")
        if type(test_id) is not str or test_id in by_test:
            raise ValueError("Stage-B selection test IDs are invalid or repeated")
        by_test[test_id] = record
    return stage0_digest, stagef_digest, by_test


def pytest_configure(config: pytest.Config) -> None:
    global _ORIGINAL_KERNEL_CALL

    from tileops.kernels.kernel_base import Kernel

    stage0_digest, stagef_digest, selected_by_test = _capture_contract()
    revision = os.environ.get("TILESIGHT_TILEOPS_REVISION", SUPPORTED_TILEOPS_REVISION)
    provider = TileOpsEntryProviderV1(tileops_revision=revision)
    _ORIGINAL_KERNEL_CALL = Kernel.__call__

    def capture_kernel_call(self, *args, **kwargs):
        if _CURRENT_TEST is None or _CURRENT_TEST not in selected_by_test:
            raise RuntimeError("Stage-B reached an unselected TileOps test boundary")
        expected = selected_by_test[_CURRENT_TEST]
        kernel_class = f"{type(self).__module__}.{type(self).__qualname__}"
        if kernel_class != expected.get("kernel_class"):
            raise RuntimeError(
                "Stage-B selected test reached a different first kernel: "
                f"expected {expected.get('kernel_class')}, observed {kernel_class}"
            )
        resolution = provider.resolve(
            self,
            call_args=args,
            call_kwargs=kwargs,
            discovering_op=None,
            launch_group_id=f"stageb:{_CURRENT_TEST}",
        )
        expected_primfunc = expected.get("primfunc_digest")
        matching = []
        for candidate in resolution.candidates:
            if candidate.prim_func is None:
                continue
            script = candidate.prim_func.script()
            digest = hashlib.sha256(script.encode("utf-8")).hexdigest()
            if digest == expected_primfunc:
                matching.append((candidate, digest))
        if len(matching) != 1:
            raise RuntimeError(
                f"Stage-B expected one frozen PrimFunc candidate, observed {len(matching)}"
            )
        candidate, primfunc_digest = matching[0]

        from tilesight_for_tilelang import profile_tilelang_kernel
        from tilesight_for_tilelang.report_validation import require_valid_report

        report = profile_tilelang_kernel(
            candidate.prim_func,
            gpu="h200",
            ir_only=True,
            specialization=dict(candidate.builder_kwargs),
            kernel_id=kernel_class,
        )
        require_valid_report(report)
        semantic_plan = report.semantic_plan
        semantic = (
            semantic_plan.get("semantic")
            if isinstance(semantic_plan, Mapping)
            else None
        )
        if not isinstance(semantic, Mapping):
            raise TypeError("Stage-B adapter report has no semantic fact tree")
        from tilesight_for_tilelang.lowering.topology import (
            SemanticStructuralDeriver,
        )
        from tilesight_for_tilelang.serialization import to_jsonable
        from tilesight_for_tilelang.vnext_codec import decode_analysis_plan_bundle

        semantic_plan_payload = _json_value(semantic_plan)
        if not isinstance(semantic_plan_payload, dict):
            raise TypeError("Stage-B adapter report has no plain semantic payload")
        bundle = decode_analysis_plan_bundle(semantic_plan_payload)
        structural_projection = SemanticStructuralDeriver().derive(
            semantic=bundle.semantic,
            parameter_bindings=tuple(sorted(candidate.builder_kwargs.items())),
        )
        _RECORDS.append(
            {
                "test_id": _CURRENT_TEST,
                "kernel_class": kernel_class,
                "source_stage0_payload_digest": stage0_digest,
                "source_stagef_payload_digest": stagef_digest,
                "expected_compiled_kernel_digest": expected.get(
                    "compiled_kernel_digest"
                ),
                "entry_resolution": encode_entry_resolution(resolution),
                "entry_id": candidate.entry_id,
                "concrete_specialization_id": candidate.concrete_specialization_id,
                "builder_kwargs": _json_value(dict(candidate.builder_kwargs)),
                "primfunc_symbol": str(
                    candidate.prim_func.attrs.get("global_symbol", "main")
                ),
                "primfunc_digest": primfunc_digest,
                "overall_status": report.overall_status,
                "semantic": _json_value(semantic),
                "structural_projection": _json_value(
                    to_jsonable(structural_projection)
                ),
                "stages": [
                    {
                        "stage": stage.stage,
                        "status": stage.status,
                        "diagnostic_codes": sorted(
                            {item.code for item in stage.diagnostics}
                        ),
                    }
                    for stage in report.stages
                ],
            }
        )
        raise _StageBBoundaryCaptured()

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
    if isinstance(error, _StageBBoundaryCaptured):
        outcome.force_result(None)


def pytest_sessionfinish(session: pytest.Session, exitstatus: int) -> None:
    output = os.environ.get("TILESIGHT_TILEOPS_STAGEB_CAPTURE")
    selection_path = os.environ.get("TILESIGHT_TILEOPS_STAGEB_SELECTION")
    if output is None or selection_path is None:
        return
    selection = _load(selection_path)
    expected_count = len(selection.get("records", ()))
    payload = {
        "schema_version": "tileops-latency-stageb-capture/v1",
        "python_hash_seed": os.environ.get("PYTHONHASHSEED"),
        "pytest_exitstatus": int(exitstatus),
        "expected_record_count": expected_count,
        "record_count": len(_RECORDS),
        "records": sorted(_RECORDS, key=lambda item: item["kernel_class"]),
    }
    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
