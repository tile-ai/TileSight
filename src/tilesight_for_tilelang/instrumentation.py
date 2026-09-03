"""Per-stage timing without coupling the report to runtime objects."""

from __future__ import annotations

from time import perf_counter
from typing import Any, Protocol

from .models import Diagnostic, StageResult, StageStatus


class StageProgressObserver(Protocol):
    """Observer for durable orchestration-boundary progress.

    The observer is deliberately given only the stable stage name at entry and
    the validated ``StageResult`` at exit.  It must not inspect compiler or
    TileSight runtime objects.
    """

    def begin(self, stage: str) -> None: ...

    def complete(self, result: StageResult) -> None: ...


class StageTimer:
    """Monotonic one-shot timer used by entry orchestration stages."""

    def __init__(
        self,
        stage: str,
        *,
        requested: bool = True,
        observer: StageProgressObserver | None = None,
    ) -> None:
        self.stage = stage
        self.requested = requested
        self._observer = observer
        self._started = perf_counter()
        self._finished = False
        if observer is not None:
            observer.begin(stage)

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
        result = StageResult(
            stage=self.stage,
            status=status,
            requested=self.requested,
            coverage=dict(coverage or {}),
            diagnostics=diagnostics,
            duration_s=perf_counter() - self._started,
            artifact_hashes=dict(artifact_hashes or {}),
        )
        if self._observer is not None:
            self._observer.complete(result)
        return result


__all__ = ["StageProgressObserver", "StageTimer"]
