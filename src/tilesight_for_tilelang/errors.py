"""Stable adapter-owned error classification helpers.

Third-party exception text is evidence for troubleshooting, never a control
protocol.  Boundaries name the adapter call site rather than claiming root
cause ownership.
"""

from __future__ import annotations

import errno
from typing import Any

from .models import Diagnostic


USER_INPUT_INVALID = "USER_INPUT_INVALID"
EXTERNAL_COMPONENT_FAILED = "EXTERNAL_COMPONENT_FAILED"
ENVIRONMENT_UNAVAILABLE = "ENVIRONMENT_UNAVAILABLE"
UNSUPPORTED_STRUCTURE = "UNSUPPORTED_STRUCTURE"
ARTIFACT_INVALID = "ARTIFACT_INVALID"
INTERNAL_INVARIANT_VIOLATION = "INTERNAL_INVARIANT_VIOLATION"
RESOURCE_EXHAUSTED = "RESOURCE_EXHAUSTED"
WORKER_TERMINATED = "WORKER_TERMINATED"

FALLBACK_ERROR_CODES = frozenset(
    {
        USER_INPUT_INVALID,
        EXTERNAL_COMPONENT_FAILED,
        ENVIRONMENT_UNAVAILABLE,
        UNSUPPORTED_STRUCTURE,
        ARTIFACT_INVALID,
        INTERNAL_INVARIANT_VIOLATION,
        RESOURCE_EXHAUSTED,
        WORKER_TERMINATED,
    }
)


class ArtifactValidationError(ValueError):
    """A boundary returned normally but violated its declared contract."""

    def __init__(self, message: str, *, boundary: str) -> None:
        super().__init__(message)
        self.boundary = boundary


def bounded_text(value: Any, *, limit: int = 500) -> str:
    text = str(value)
    if len(text) <= limit:
        return text
    return text[: max(0, limit - 1)] + "…"


def is_confirmed_resource_exhaustion(error: BaseException) -> bool:
    """Return true only for typed/errno-backed resource exhaustion.

    A killed process or an exception message containing "OOM" is not proof.
    """

    if isinstance(error, MemoryError):
        return True
    if isinstance(error, OSError) and error.errno in {
        errno.EDQUOT,
        errno.ENOMEM,
        errno.ENOSPC,
    }:
        return True
    error_type = type(error)
    return (
        error_type.__name__ == "OutOfMemoryError"
        and error_type.__module__.startswith(("torch", "cuda"))
    )


def diagnostic_from_exception(
    error: BaseException,
    *,
    code: str,
    boundary: str,
    message: str,
    severity: str = "error",
    category: str | None = None,
    stage: str | None = None,
    suggestion: str | None = None,
) -> Diagnostic:
    resolved_code = RESOURCE_EXHAUSTED if is_confirmed_resource_exhaustion(error) else code
    resolved_category = "environment" if resolved_code == RESOURCE_EXHAUSTED else category
    return Diagnostic(
        code=resolved_code,
        severity=severity,
        message=message,
        details={
            "exception_type": type(error).__name__,
            "exception_module": type(error).__module__,
            "exception_message": bounded_text(error),
        },
        category=resolved_category,
        stage=stage,
        suggestion=suggestion,
        boundary=boundary,
    )


__all__ = [
    "ARTIFACT_INVALID",
    "ENVIRONMENT_UNAVAILABLE",
    "EXTERNAL_COMPONENT_FAILED",
    "FALLBACK_ERROR_CODES",
    "INTERNAL_INVARIANT_VIOLATION",
    "RESOURCE_EXHAUSTED",
    "UNSUPPORTED_STRUCTURE",
    "USER_INPUT_INVALID",
    "WORKER_TERMINATED",
    "ArtifactValidationError",
    "bounded_text",
    "diagnostic_from_exception",
    "is_confirmed_resource_exhaustion",
]
