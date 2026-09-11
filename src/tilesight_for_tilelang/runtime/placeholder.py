"""No execution: preserve request provenance and state that runtime is absent."""
from __future__ import annotations

from ..contracts.runtime.requests import RuntimeRequest
from ..contracts.runtime.results import RuntimeResult


class NotImplementedRuntime:
    def run(self, request: RuntimeRequest) -> RuntimeResult:
        if type(request) is not RuntimeRequest:
            raise TypeError("runtime requires exactly RuntimeRequest")
        return RuntimeResult(
            request_id=request.request_id,
            request_digest=request.digest,
            identity=request.identity,
            case_id=request.case_id,
            capture_id=request.capture_id,
            status="not_run",
            timing_scope=request.timing_scope,
            reason="runtime_not_implemented",
        )


__all__ = ["NotImplementedRuntime"]
