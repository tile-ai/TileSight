"""Finite constructive schedule records."""
from dataclasses import dataclass


@dataclass(frozen=True)
class FinitePipelineSchedule:
    makespan_s: float
    anchor_times_s: tuple[tuple[str, float], ...]
    resource_orders: tuple[tuple[str, tuple[str, ...]], ...]
    inserted_boundary_resource_users: tuple[tuple[str, str], ...]
    tie_choices: tuple[tuple[str, ...], ...]
    event_count: int
    constraint_count: int
    scope: str = "constructive finite extension of a searched periodic witness"
    ordered_async_consumption: dict | None = None
