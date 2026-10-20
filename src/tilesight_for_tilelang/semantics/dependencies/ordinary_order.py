"""Read-only completion order of the actual official serial region tree.

Coordinates supplied here are validated source-to-target ordinal projections,
not a new dependency inference. Independent endpoint intervals stay independent
unless an explicit equation relates them.
"""
from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class Frame:
    kind: str
    scope: tuple
    position: object
    trips: Optional[int] = None
    serial: bool = True


@dataclass(frozen=True)
class Position:
    launch: str
    operation: str
    frames: tuple


@dataclass(frozen=True)
class LoopSite:
    launch: str
    scope: tuple
    loop_id: str
    trips: object
    serial: bool
    region: object
    frames: tuple = ()


@dataclass(frozen=True)
class ExecutionIndex:
    sites: dict
    loops: dict
    gaps: tuple = ()


@dataclass(frozen=True)
class Equation:
    delta: int
    target_interval: tuple


@dataclass(frozen=True)
class OrderResult:
    status: str
    rule: str = ""
    scope: tuple = ()
    detail: tuple = ()
    gap: str = ""


def execution_index(program, sight):
    """Inventory public regions; actor order is never treated as completion."""
    sites, loops, gaps = {}, {}, []

    def site(op, launch, frames):
        key = (launch, op.op_id)
        if key in sites:
            gaps.append("duplicate_official_operation_site")
        else:
            sites[key] = Position(launch, op.op_id, frames)

    def walk(region, launch, path, frames):
        if isinstance(region, sight.Sequence):
            for position, child in enumerate(region.children):
                walk(child, launch, path + ("child", position),
                     frames + (Frame("sequence", path, position),))
        elif isinstance(region, sight.Loop):
            serial = not isinstance(region.body, sight.Pipeline)
            key = (launch, path)
            loops[key] = LoopSite(launch, path, region.loop_id, region.trip_count, serial, region, frames)
            count = region.trip_count if type(region.trip_count) is int else None
            for section in ("prologue", "body", "epilogue"):
                child = getattr(region, section)
                if child is not None:
                    walk(child, launch, path + (section,),
                         frames + (Frame("loop", path, section, count, serial),))
        elif isinstance(region, sight.Pipeline):
            for actor in region.actors:
                for op in actor.ops:
                    site(op, launch, frames + (Frame("pipeline", path, actor.name),))
        elif hasattr(region, "op_id"):
            site(region, launch, frames)
        else:
            gaps.append("official_region_kind_not_indexed")

    for launch in program.launches:
        walk(launch.body, launch.name, ("body",), ())
    return ExecutionIndex(sites, loops, tuple(dict.fromkeys(gaps)))


def _interval(value, extent):
    return (isinstance(value, tuple) and len(value) == 2
            and all(type(x) is int for x in value)
            and 0 <= value[0] <= value[1] <= extent)


def serial_order(source, target, source_iterations, target_iterations, equations, *, same_instance):
    """Prove done→start for every pair in the supplied endpoint families.

    Keys are actual loop scopes in the execution index. Iteration intervals are
    half-open ordinals, and equations relate only the same actual loop. Source
    provenance, participants and conditional case identity remain caller-owned.
    """
    def gap(reason):
        return OrderResult("gap", gap=reason)

    if source.launch != target.launch or not same_instance:
        return gap("ordinary_work_instances_not_identical")
    left = {f.scope: f for f in source.frames if f.kind == "loop" and f.position == "body"}
    right = {f.scope: f for f in target.frames if f.kind == "loop" and f.position == "body"}
    for frames, selected in ((left, source_iterations), (right, target_iterations)):
        if set(selected) != set(frames):
            return gap("ordinary_iteration_mapping_missing_or_extra")
        for scope, frame in frames.items():
            if frame.trips is None:
                return gap("ordinary_target_trip_count_unresolved")
            if not _interval(selected[scope], frame.trips):
                return gap("ordinary_iteration_selection_outside_target")
    # Validate every mapping before deriving an intersection or early ordering
    # witness. An outer ordering must not hide an invalid inner projection.
    for scope in left.keys() & right.keys():
        if left[scope].trips != right[scope].trips or left[scope].serial != right[scope].serial:
            return gap("ordinary_shared_loop_definition_mismatch")
    for scope, equation in equations.items():
        if scope not in left or scope not in right:
            return gap("ordinary_axis_equation_not_in_both_endpoints")
        if type(equation.delta) is not int:
            return gap("ordinary_axis_delta_not_integral")
        if not _interval(equation.target_interval, right[scope].trips):
            return gap("ordinary_axis_target_interval_outside_target")
        implied = tuple(x - equation.delta for x in equation.target_interval)
        if not _interval(implied, left[scope].trips):
            return gap("ordinary_axis_source_interval_outside_target")
    if any(a == b for selected in (source_iterations, target_iterations) for a, b in selected.values()):
        return OrderResult("empty", rule="empty_endpoint_family")
    distances = {}
    for scope in left.keys() & right.keys():
        a, b = source_iterations[scope], target_iterations[scope]
        equation = equations.get(scope)
        if equation is None:
            distances[scope] = (b[0] - a[1] + 1, b[1] - a[0] - 1)
        else:
            lo = max(b[0], equation.target_interval[0], a[0] + equation.delta)
            hi = min(b[1], equation.target_interval[1], a[1] + equation.delta)
            if lo >= hi:
                return OrderResult("empty", rule="empty_axis_equation_domain", scope=scope)
            distances[scope] = (equation.delta, equation.delta)
    for a, b in zip(source.frames, target.frames):
        if a.kind != b.kind or a.scope != b.scope:
            return gap("ordinary_execution_ancestry_not_shared")
        if a.kind == "sequence":
            if a.position != b.position:
                if a.position < b.position:
                    return OrderResult("consumed", "sequence_completion", a.scope,
                                       (a.position, b.position))
                return gap("ordinary_sequence_order_reversed")
        elif a.kind == "loop":
            if not a.serial or not b.serial:
                return gap("ordinary_pipeline_interior_not_serial")
            if a.position != b.position:
                ranks = {"prologue": 0, "body": 1, "epilogue": 2}
                if ranks[a.position] < ranks[b.position]:
                    return OrderResult("consumed", "serial_section_completion", a.scope,
                                       (a.position, b.position))
                return gap("ordinary_loop_section_order_reversed")
            if a.position == "body":
                lower, upper = distances[a.scope]
                if lower < 0:
                    return gap("ordinary_iteration_order_may_reverse")
                if lower > 0:
                    return OrderResult("consumed", "serial_iteration_completion", a.scope,
                                       (lower, upper))
                # Positive-distance pairs are ordered; equal-distance pairs
                # still need an inner completion-order witness.
        else:
            return gap("ordinary_pipeline_interior_not_serial")
    return gap("ordinary_same_instance_has_no_completion_order")
