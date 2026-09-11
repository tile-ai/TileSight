"""Shared immutable table and timeline data for every renderer."""
from __future__ import annotations
from dataclasses import dataclass
from typing import Any

@dataclass(frozen=True)
class ReportTable:
    name: str
    columns: tuple[str, ...]
    rows: tuple[tuple[Any, ...], ...]

    def __post_init__(self) -> None:
        if not self.name or not self.columns or len(self.columns) != len(set(self.columns)):
            raise ValueError("report table requires a name and unique columns")
        if any(len(row) != len(self.columns) for row in self.rows):
            raise ValueError(f"table {self.name!r} contains a malformed row")


@dataclass(frozen=True)
class TimelineResourceLane:
    resource: str
    offset_s: float
    service_time_s: float


@dataclass(frozen=True)
class TimelineEntry:
    request_id: str
    region_id: str
    phase_id: str
    start_s: float
    duration_s: float
    period_s: float
    resources: tuple[TimelineResourceLane, ...]


@dataclass(frozen=True)
class ReportViewModel:
    schema_version: str
    overall_status: str
    report_digest: str | None
    tables: tuple[ReportTable, ...]
    timeline: tuple[TimelineEntry, ...]
