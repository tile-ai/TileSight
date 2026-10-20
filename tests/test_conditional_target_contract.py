"""Official target experiments, not a claim of adapter branch admission."""

import pytest

from conftest import needs_tilesight

pytestmark = needs_tilesight


def _target():
    from tilesight_for_tilelang import backend
    ts = backend.load()
    s = ts.sight
    builder = s.KernelBuilder("main", grid={"x": 4}, threads=128, residency=1)
    source = builder.tensor("A", (512,), "fp32")
    destination = builder.tensor("B", (512,), "fp32")
    state = builder.fragment("state", (128,), "fp32", carried=True)
    load = builder.copy(source[s.tiles("x")], state, engine="ldst", name="load")
    with builder.loop("yes", builder.from_work_group()):
        yes = builder.elementwise("yes_write", [state], state, (("add", 2.0, "cuda"),))
        with builder.loop("inner", builder.from_work_group()):
            inner = builder.elementwise("inner_write", [state], state, (("add", 3.0, "cuda"),))
    with builder.loop("no", builder.from_work_group()):
        no = builder.elementwise("no_write", [state], state, (("add", 1.0, "cuda"),))
    store = builder.copy(state, destination[s.tiles("x")], engine="ldst", name="store")
    groups = tuple((name, s.WorkGroup(loop_trip_counts=counts)) for name, counts in (
        ("no", (("yes", 0), ("inner", 1), ("no", 1))),
        ("yes0", (("yes", 1), ("inner", 0), ("no", 0))),
        ("yes1", (("yes", 1), ("inner", 1), ("no", 0)))))
    order = tuple(s.WorkRun(name, 1) for name in ("no", "yes1", "no", "yes0"))
    units = s.WorkUnits(groups=groups, order=order)
    return ts, builder.program(name="conditional_contract", work_units=units), units, (load, yes, inner, no, store)


def test_mixed_cta_choices_keep_nested_multiplicity_and_original_order():
    from tilesight_for_tilelang import backend
    ts, program, units, operations = _target()
    result = backend.analyze(ts, program, backend.arch(ts))
    assert len(program.launches) == 1
    assert program.launches[0].work_units.instance_group_ids() == ["no", "yes1", "no", "yes0"]
    by_id = {op.op_id: op for op in result.ops.values()}
    load, yes, inner, no, store = (by_id[op.op_id] for op in operations)
    assert (load.count, yes.count, inner.count, no.count, store.count) == (4, 2, 1, 2, 4)
    assert (yes.executed_flops, inner.executed_flops, no.executed_flops) == (512, 384, 256)
    assert load.executed_bytes == store.executed_bytes == 4 * 128 * 4
    assert result.launch("main").kernel_body_s > 0
    assert {group.key.work_group_id for group in inner.cost_groups if group.count} == {"yes1"}
    assert {group.key.work_group_id for group in yes.cost_groups if group.count} == {"yes0", "yes1"}
    assert {group.key.work_group_id for group in no.cost_groups if group.count} == {"no"}


def test_carried_state_is_a_touch_not_an_official_reaching_write_proof():
    from tilesight_for_tilelang import backend
    from tilesight.modeling.program.lowering import lower_launch
    ts, program, units, operations = _target()
    load, yes, inner, no, store = operations
    # These are deliberately direct official objects. Adapter SSA and source
    # activation-domain projection need separate tests before public admission.
    # Official carried buffers are represented as touches in reads, even for
    # writes. Empty writes here cannot mean "this operation has no write effect".
    assert all(op.reads == ("state",) and not op.writes for op in operations)
    for name, group in units.groups:
        lowered = lower_launch(program.launches[0], name, group, backend.options(ts))
        assert dict(lowered.trip_counts) == dict(group.loop_trip_counts)
        assert set(lowered.phases) == {op.op_id for op in operations}
        # Serial phases are ordered by the region tree; their reads/writes do
        # not reconstruct the conditional source value flow.
        assert all(not phase.reads and not phase.writes for phase in lowered.phases.values())


@pytest.mark.parametrize("trips", [0, 1])
def test_selector_boundary_work_is_not_guarded_by_body_trip_count(trips):
    from tilesight_for_tilelang import backend
    ts = backend.load()
    s = ts.sight
    builder = s.KernelBuilder("main", grid={"x": 1}, threads=128, residency=1)
    value = builder.fragment("x", (128,), "fp32", carried=True)
    with builder.loop("selector", builder.from_work_group()) as loop:
        with loop.prologue():
            before = builder.elementwise("before", [], value, (("add", 1.0, "cuda"),))
        body = builder.elementwise("selected", [value], value, (("add", 1.0, "cuda"),))
        with loop.epilogue():
            after = builder.elementwise("after", [value], value, (("add", 1.0, "cuda"),))
    units = s.WorkUnits(groups=(("g", s.WorkGroup(loop_trip_counts=(("selector", trips),))),),
                        order=(s.WorkRun("g", 1),))
    result = backend.analyze(ts, builder.program(work_units=units), backend.arch(ts))
    counts = {op.op_id: op.count for op in result.ops.values()}
    assert (counts[before.op_id], counts[body.op_id], counts[after.op_id]) == (1, trips, 1)
