"""Deterministic evidence helpers shared by bounded inventory scanners."""

from __future__ import annotations

import inspect
from hashlib import sha256
from pathlib import Path
from typing import Any

from ...providers import resolve_python_symbol
from ..registry import InventoryContext, ScannerResult
from ..types import (
    InventoryObservation,
    ScanCompleteness,
    ScannerRun,
    SourceEvidence,
)

SCANNER_EVIDENCE_ERRORS = (
    AttributeError,
    ImportError,
    LookupError,
    ModuleNotFoundError,
    OSError,
    TypeError,
    ValueError,
)


def source_evidence(
    context: InventoryContext, source: Path, symbol: str
) -> SourceEvidence:
    resolved = source.resolve()
    try:
        relative = resolved.relative_to(context.adapter_repository_root).as_posix()
    except ValueError as error:
        raise ValueError(
            f"inventory source is outside adapter repository: {resolved}"
        ) from error
    return SourceEvidence(
        context.adapter_repository,
        context.adapter_revision,
        relative,
        symbol,
        f"sha256:{sha256(resolved.read_bytes()).hexdigest()}",
    )


def symbol_evidence(context: InventoryContext, symbol: str) -> SourceEvidence:
    value: Any = resolve_python_symbol(symbol)
    source = inspect.getsourcefile(value)
    if source is None:
        raise ValueError(f"cannot locate source file for {symbol!r}")
    return source_evidence(context, Path(source), symbol)


def scanner_result(
    scanner: Any,
    observations: list[InventoryObservation] | tuple[InventoryObservation, ...],
    *,
    completeness: ScanCompleteness = ScanCompleteness.COMPLETE,
    diagnostic_codes: tuple[str, ...] = (),
) -> ScannerResult:
    ordered = tuple(sorted(observations, key=lambda item: item.identity))
    run = ScannerRun(
        scanner.scanner_id,
        scanner.scanner_version,
        scanner.scope_id,
        completeness,
        tuple(sorted(item.subject_key for item in ordered)),
        tuple(sorted(diagnostic_codes)),
    )
    return ScannerResult(run, ordered)


__all__ = [
    "SCANNER_EVIDENCE_ERRORS",
    "scanner_result",
    "source_evidence",
    "symbol_evidence",
]
