"""Per-stage timing without coupling the report to runtime objects."""

from __future__ import annotations

from time import perf_counter
from typing import Any

from .models import Diagnostic, StageResult, StageStatus


class StageTimer:
    """Monotonic one-shot timer used by entry orchestration stages."""

    def __init__(self, stage: str, *, requested: bool = True) -> None:
        self.stage = stage
        self.requested = requested
        self._started = perf_counter()
        self._finished = False

    def finish(
        self,
        status: StageStatus,
        *,
        coverage: dict[str, Any] | None = None,
        diagnostics: tuple[Diagnostic, ...] = (),
        artifact_hashes: dict[str, str] | None = None,
    ) -> StageResult:
        if self._finished:
            raise RuntimeError(f"stage timer {self.stage!r} was already finished")
        self._finished = True
        return StageResult(
            stage=self.stage,
            status=status,
            requested=self.requested,
            coverage=dict(coverage or {}),
            diagnostics=diagnostics,
            duration_s=perf_counter() - self._started,
            artifact_hashes=dict(artifact_hashes or {}),
        )
