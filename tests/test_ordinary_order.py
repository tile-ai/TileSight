"""Actual serial topology plus relative ordinals; no fake inferred same-round."""
from dataclasses import dataclass
from types import SimpleNamespace

import pytest

from conftest import needs_tilesight
from tilesight_for_tilelang.semantics.dependencies.ordinary_order import (
    Equation, Frame, Position, execution_index, serial_order,
)


@dataclass
class Op:
    op_id: str


@dataclass
class Sequence:
    children: tuple


@dataclass
class Pipeline:
    actors: tuple


@dataclass
class Loop:
    loop_id: str
    trip_count: object
    body: object
    prologue: object = None
    epilogue: object = None


SIGHT = SimpleNamespace(Sequence=Sequence, Loop=Loop, Pipeline=Pipeline)


def index(region):
    return execution_index(SimpleNamespace(launches=(SimpleNamespace(name="main", body=region),)), SIGHT)


def compare(idx, a, b, left=None, right=None, equations=None, same_instance=True):
    return serial_order(idx.sites["main", a], idx.sites["main", b],
                        left or {}, right or {}, equations or {}, same_instance=same_instance)


def test_nested_sequences_use_common_ancestor():
    idx = index(Sequence((Sequence((Op("a"),)), Sequence((Op("b"),)))))
    result = compare(idx, "a", "b")
    assert result.status == "consumed" and result.scope == ("body",)
    assert result.rule == "sequence_completion" and result.detail == (0, 1)
    assert compare(idx, "b", "a").status == "gap"
    assert compare(idx, "a", "b", same_instance=False).status == "gap"


@pytest.mark.parametrize("delta,expected", [(0, "consumed"), (1, "consumed"), (-1, "gap")])
def test_explicit_iteration_equation(delta, expected):
    idx = index(Loop("k", 4, Sequence((Op("a"), Op("b")))))
    scope = ("body",)
    target = (max(0, delta), min(4, 4 + delta))
    result = compare(idx, "a", "b", {scope: (0, 4)}, {scope: (0, 4)},
                     {scope: Equation(delta, target)})
    assert result.status == expected


def test_equal_intervals_do_not_imply_equal_iterations():
    idx = index(Loop("k", 4, Sequence((Op("a"), Op("b")))))
    scope = ("body",)
    result = compare(idx, "a", "b", {scope: (0, 4)}, {scope: (0, 4)})
    assert result.gap == "ordinary_iteration_order_may_reverse"


def test_independent_intervals_can_prove_strictly_later_iteration():
    idx = index(Loop("k", 4, Sequence((Op("a"), Op("b")))))
    scope = ("body",)
    # Static order is reversed, but every source instance finishes earlier.
    result = compare(idx, "b", "a", {scope: (0, 2)}, {scope: (2, 4)})
    assert result.rule == "serial_iteration_completion"
    assert result.detail == (1, 3)


@pytest.mark.parametrize("kind", ["RAW", "WAR", "WAW"])
def test_next_iteration_self_completion_does_not_depend_on_hazard_kind(kind):
    idx = index(Loop("k", 3, Op("a")))
    scope = ("body",)
    assert compare(idx, "a", "a", {scope: (0, 2)}, {scope: (1, 3)},
                   {scope: Equation(1, (1, 3))}).status == "consumed"
    assert compare(idx, "a", "a", {scope: (0, 3)}, {scope: (0, 3)},
                   {scope: Equation(0, (0, 3))}).status == "gap"


def test_outer_iteration_order_wins_over_inner_order():
    idx = index(Loop("i", 3, Loop("j", 3, Sequence((Op("a"), Op("b"))))))
    outer, inner = ("body",), ("body", "body")
    intervals = {outer: (0, 3), inner: (0, 3)}
    equations = {outer: Equation(-1, (0, 2)), inner: Equation(1, (1, 3))}
    assert compare(idx, "a", "b", intervals, intervals, equations).status == "gap"
    equations = {outer: Equation(1, (1, 3)), inner: Equation(-1, (0, 2))}
    assert compare(idx, "b", "a", intervals, intervals, equations).rule == "serial_iteration_completion"


@pytest.mark.parametrize("trips", [0, 1, 3])
def test_loop_sections_include_zero_trip_entry_and_exit(trips):
    idx = index(Loop("k", trips, Op("body"), Op("pre"), Op("post")))
    scope = ("body",)
    assert compare(idx, "pre", "post").rule == "serial_section_completion"
    result = compare(idx, "pre", "body", right={scope: (0, trips)})
    assert result.status == ("empty" if trips == 0 else "consumed")
    result = compare(idx, "body", "post", left={scope: (0, trips)})
    assert result.status == ("empty" if trips == 0 else "consumed")
    assert compare(idx, "post", "pre").status == "gap"


def test_independent_sibling_loops_complete_in_sequence_order():
    idx = index(Sequence((Loop("i", 3, Op("a")), Loop("j", 7, Op("b")))))
    result = compare(idx, "a", "b", {("body", "child", 0): (0, 3)},
                     {("body", "child", 1): (2, 5)})
    assert result.rule == "sequence_completion"


def test_invalid_mapping_is_not_hidden_by_outer_order_or_empty_selection():
    idx = index(Sequence((Loop("i", 3, Op("a")), Loop("j", 3, Op("b")))))
    x, y = ("body", "child", 0), ("body", "child", 1)
    assert compare(idx, "a", "b", {x: (0, 0)}, {y: (0, 4)}).gap == \
        "ordinary_iteration_selection_outside_target"
    assert compare(idx, "a", "b", {}, {y: (0, 0)}).gap == \
        "ordinary_iteration_mapping_missing_or_extra"


def test_axis_equation_cannot_clip_unmapped_instances():
    idx = index(Loop("k", 3, Sequence((Op("a"), Op("b")))))
    scope = ("body",)
    result = compare(idx, "a", "b", {scope: (0, 2)}, {scope: (1, 3)},
                     {scope: Equation(1, (0, 3))})
    assert result.gap == "ordinary_axis_source_interval_outside_target"
    result = compare(idx, "a", "b", {scope: (0, 1)}, {scope: (2, 3)},
                     {scope: Equation(0, (0, 3))})
    assert result.status == "empty"


def test_empty_selection_cannot_hide_inconsistent_shared_loop_definition():
    scope = ("body",)
    source = Position("main", "a", (Frame("loop", scope, "body", 3),))
    target = Position("main", "b", (Frame("loop", scope, "body", 4),))
    result = serial_order(source, target, {scope: (0, 0)}, {scope: (0, 1)}, {}, same_instance=True)
    assert result.gap == "ordinary_shared_loop_definition_mismatch"


def test_pipeline_order_is_not_invented_from_actor_or_operation_order():
    pipeline = Pipeline((SimpleNamespace(name="actor", ops=(Op("a"), Op("b"))),))
    idx = index(Sequence((Loop("k", 3, pipeline), Op("after"))))
    scope = ("body", "child", 0)
    selection = {scope: (0, 3)}
    assert compare(idx, "a", "b", selection, selection,
                   {scope: Equation(0, (0, 3))}).gap == "ordinary_pipeline_interior_not_serial"
    # The whole preceding region still completes before the next child.
    assert compare(idx, "a", "after", selection).rule == "sequence_completion"


def test_different_launch_and_same_operation_are_not_ordered():
    p = Position("main", "a", (Frame("sequence", (), 0),))
    q = Position("other", "b", (Frame("sequence", (), 1),))
    assert serial_order(p, q, {}, {}, {}, same_instance=True).status == "gap"
    assert serial_order(p, p, {}, {}, {}, same_instance=True).status == "gap"


def test_unknown_work_group_trips_and_duplicate_sites_remain_visible():
    idx = index(Loop("k", object(), Op("a")))
    assert compare(idx, "a", "a", {("body",): (0, 1)}, {("body",): (0, 1)}).gap == \
        "ordinary_target_trip_count_unresolved"
    assert index(Sequence((Op("a"), Op("a")))).gaps == ("duplicate_official_operation_site",)


@needs_tilesight
@pytest.mark.parametrize("trips", [0, 1, 3])
def test_official_analyze_consumes_serial_region_order_and_exact_work(trips):
    from tilesight_for_tilelang import backend
    ts = backend.load()
    kb = ts.sight.KernelBuilder("main", grid={"x": 1}, threads=128, residency=1)
    fragment = kb.fragment("x", (128,), "fp32")

    def operation(name):
        return kb.elementwise(name, [], fragment, (("add", 1.0, "cuda"),))

    with kb.loop("k", trips) as loop:
        with loop.prologue():
            pre = operation("pre")
        first, second = operation("first"), operation("second")
        with loop.epilogue():
            post = operation("post")
    program = kb.program(name="serial_order_test")
    indexed = execution_index(program, ts.sight)
    assert not indexed.gaps
    (scope,) = (key[1] for key in indexed.loops)
    assert compare(indexed, pre.op_id, post.op_id).rule == "serial_section_completion"
    selected = {scope: (0, trips)}
    result = compare(indexed, first.op_id, second.op_id, selected, selected,
                     {scope: Equation(0, (0, trips))})
    assert result.status == ("empty" if trips == 0 else "consumed")
    analysis = backend.analyze(ts, program, backend.arch(ts))
    counts = {op.op_id: op.count for op in analysis.ops.values()}
    assert counts.get(pre.op_id, 0) == counts.get(post.op_id, 0) == 1
    assert counts.get(first.op_id, 0) == counts.get(second.op_id, 0) == trips
    serial_total = sum(group.count * group.completion_latency_s
                       for op in analysis.ops.values() for group in op.cost_groups)
    assert analysis.launch("main").kernel_body_s == pytest.approx(serial_total)
