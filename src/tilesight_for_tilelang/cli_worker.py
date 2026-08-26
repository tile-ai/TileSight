"""Private short-lived worker for the public CLI controller."""

from __future__ import annotations

import sys
from pathlib import Path

from .cli_contracts import (
    CliProfileRequest,
    atomic_write_json,
    load_json_object,
    worker_failure_payload,
)
from .errors import (
    ARTIFACT_INVALID,
    INTERNAL_INVARIANT_VIOLATION,
    RESOURCE_EXHAUSTED,
    WORKER_TERMINATED,
    ArtifactValidationError,
    bounded_text,
    is_confirmed_resource_exhaustion,
)


def _write_failure(path: Path, error: BaseException, *, interrupted: bool = False) -> None:
    code = (
        WORKER_TERMINATED
        if interrupted
        else RESOURCE_EXHAUSTED
        if is_confirmed_resource_exhaustion(error)
        else ARTIFACT_INVALID
        if isinstance(error, ArtifactValidationError)
        else INTERNAL_INVARIANT_VIOLATION
    )
    atomic_write_json(
        path,
        worker_failure_payload(
            code=code,
            boundary=getattr(error, "boundary", "adapter.worker"),
            exception_type=type(error).__name__,
            exception_message=bounded_text(error),
        ),
    )


def run(request_path: Path, report_path: Path, failure_path: Path) -> int:
    try:
        request = CliProfileRequest.from_payload(load_json_object(request_path))
        from .api import profile
        from .report_validation import require_valid_report

        report = profile(**request.profile_kwargs)
        atomic_write_json(report_path, require_valid_report(report))
        return 0
    except KeyboardInterrupt as error:
        _write_failure(failure_path, error, interrupted=True)
        return 130
    except BaseException as error:
        _write_failure(failure_path, error)
        return 1


def main(argv: list[str] | None = None) -> int:
    arguments = list(sys.argv[1:] if argv is None else argv)
    if len(arguments) != 3:
        return 2
    return run(*(Path(item) for item in arguments))


if __name__ == "__main__":
    raise SystemExit(main())
