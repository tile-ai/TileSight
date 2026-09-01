"""Observation-only pytest plugin for the Stage-R1 TileOps entry provider.

The plugin stops at the first selected ``Kernel.__call__`` boundary, asks the
versioned private provider to materialize TIR, records the resolution, and then
prevents kernel execution.  It never changes TileOps dispatch or adapter model
semantics.
"""

from __future__ import annotations

import dataclasses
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

_RECORDS: list[dict[str, Any]] = []
_CURRENT_TEST: str | None = None
_KERNEL_OWNERS: dict[int, dict[str, Any]] = {}
_ORIGINAL_KERNEL_CALL = None
_ORIGINAL_GET_OR_BUILD = None


class _EntryBoundaryCaptured(Exception):
    pass


def _type_id(value: Any) -> str:
    return f"{type(value).__module__}.{type(value).__qualname__}"


def _entry_kernels(value: Any) -> list[Any]:
    from tileops.kernels.kernel_base import Kernel

    if isinstance(value, Kernel):
        return [value]
    if isinstance(value, (tuple, list)):
        return [kernel for item in value for kernel in _entry_kernels(item)]
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return [
            kernel
            for field in dataclasses.fields(value)
            for kernel in _entry_kernels(getattr(value, field.name))
        ]
    return []


def _launch_group_id(test_id: str | None, owner: dict[str, Any]) -> str:
    payload = json.dumps(
        {"test_id": test_id, "owner": owner},
        sort_keys=True,
        separators=(",", ":"),
    )
    return "tlg1:" + hashlib.sha256(payload.encode("utf-8")).hexdigest()


def pytest_configure(config: pytest.Config) -> None:
    global _ORIGINAL_KERNEL_CALL, _ORIGINAL_GET_OR_BUILD

    from tileops.kernels.kernel_base import Kernel
    from tileops.ops.op_base import Op

    revision = os.environ.get("TILESIGHT_TILEOPS_REVISION", SUPPORTED_TILEOPS_REVISION)
    provider = TileOpsEntryProviderV1(tileops_revision=revision)
    _ORIGINAL_KERNEL_CALL = Kernel.__call__
    _ORIGINAL_GET_OR_BUILD = Op.get_or_build_kernel

    def observed_get_or_build(self, name, inputs=(), *, key=None, build=None):
        entry = _ORIGINAL_GET_OR_BUILD(self, name, inputs, key=key, build=build)
        owner = {
            "discovering_op": _type_id(self),
            "role": str(name),
        }
        for kernel in _entry_kernels(entry):
            _KERNEL_OWNERS[id(kernel)] = owner
        return entry

    def capture_kernel_call(self, *args, **kwargs):
        owner = _KERNEL_OWNERS.get(id(self), {"discovering_op": None, "role": None})
        launch_group = _launch_group_id(_CURRENT_TEST, owner)
        resolution = provider.resolve(
            self,
            call_args=args,
            call_kwargs=kwargs,
            discovering_op=owner["discovering_op"],
            launch_group_id=launch_group,
        )
        _RECORDS.append(
            {
                "test_id": _CURRENT_TEST,
                "kernel_class": _type_id(self),
                "discovering_op": owner["discovering_op"],
                "role": owner["role"],
                "launch_group_id": launch_group,
                "resolution": encode_entry_resolution(resolution),
            }
        )
        raise _EntryBoundaryCaptured()

    Op.get_or_build_kernel = observed_get_or_build
    Kernel.__call__ = capture_kernel_call


def pytest_unconfigure(config: pytest.Config) -> None:
    from tileops.kernels.kernel_base import Kernel
    from tileops.ops.op_base import Op

    if _ORIGINAL_KERNEL_CALL is not None:
        Kernel.__call__ = _ORIGINAL_KERNEL_CALL
    if _ORIGINAL_GET_OR_BUILD is not None:
        Op.get_or_build_kernel = _ORIGINAL_GET_OR_BUILD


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
    if isinstance(error, _EntryBoundaryCaptured):
        outcome.force_result(None)


def pytest_sessionfinish(session: pytest.Session, exitstatus: int) -> None:
    output = os.environ.get("TILESIGHT_TILEOPS_ENTRY_CAPTURE")
    if not output:
        return
    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    status_counts: dict[str, int] = {}
    for record in _RECORDS:
        status = record["resolution"]["status"]
        status_counts[status] = status_counts.get(status, 0) + 1
    payload = {
        "schema_version": "tileops-entry-provider-observation/v1",
        "observation_policy": "first_kernel_boundary_no_kernel_execution",
        "provider_revision": os.environ.get(
            "TILESIGHT_TILEOPS_REVISION", SUPPORTED_TILEOPS_REVISION
        ),
        "pytest_exitstatus": int(exitstatus),
        "record_count": len(_RECORDS),
        "unique_kernel_class_count": len({item["kernel_class"] for item in _RECORDS}),
        "status_counts": dict(sorted(status_counts.items())),
        "records": _RECORDS,
    }
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
