"""Auditable finite-loop visits; no expression evaluation or cost model."""
from dataclasses import dataclass


@dataclass(frozen=True)
class InactiveRegionVisit:
    """A subtree skipped by the same finite walk that emits source actions.

    Participant coordinates are explicit: a partial-thread skip never proves
    inactivity of the whole actor. Future loop iterations use a half-open range.
    """

    actor_id: str
    cta_coordinates: tuple[tuple[str, int], ...]
    iteration_coordinates: tuple[tuple[str, int], ...]
    state_sequence: int
    region_ids: tuple[str, ...]
    reason: str
    cause_fact_id: str
    participant_coordinates: tuple[tuple[int, ...], ...]
    loop_visit_index: int | None = None
    omitted_iteration_range: tuple[int, int] | None = None

    def __post_init__(self):
        if self.reason not in {"zero_trip", "unselected_branch", "loop_exit"}:
            raise ValueError("unknown inactive region reason")
        if not self.region_ids or self.state_sequence < 0:
            raise ValueError("invalid inactive region scope/state")
        if self.omitted_iteration_range is not None and (
            self.reason != "loop_exit"
            or self.loop_visit_index is None
            or self.omitted_iteration_range[0] >= self.omitted_iteration_range[1]
        ):
            raise ValueError("invalid omitted loop iteration range")


@dataclass(frozen=True)
class LoopVisit:
    """One entry into a loop in a specific actor/CTA/outer-iteration context.

    executed_iterations counts body entries, including an iteration that exits
    through break. It does not claim that all work in that iteration completed.
    Bounds are evaluated once, at state_sequence, before any body execution.
    """

    loop_id: str
    region_id: str
    axis_id: str
    actor_id: str
    cta_coordinates: tuple[tuple[str, int], ...]
    outer_iterations: tuple[tuple[str, int], ...]
    state_sequence: int
    start: int
    trip_count: int
    executed_iterations: int
    extent_expression_id: str | None
    exit_control_id: str | None = None
    exit_iteration_coordinate: int | None = None

    def __post_init__(self):
        if (self.trip_count < 0 or self.state_sequence < 0
                or not 0 <= self.executed_iterations <= self.trip_count):
            raise ValueError("invalid contextual loop count/state sequence")
        if (self.exit_control_id is None) != (self.exit_iteration_coordinate is None):
            raise ValueError("loop exit requires control and coordinate together")
        if self.exit_iteration_coordinate is not None and (
            self.executed_iterations == 0
            or self.exit_iteration_coordinate != self.start + self.executed_iterations - 1
        ):
            raise ValueError("loop exit coordinate disagrees with body-entry count")
