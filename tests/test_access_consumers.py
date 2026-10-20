"""One access authority for dependency operands, state candidates and SSA."""

from dataclasses import replace

import pytest
from conftest import needs_tilelang

from tilesight_for_tilelang.errors import Refusal
from tilesight_for_tilelang.semantics.contracts import (
    AccessFact, Buf, InitialWrite, LoopN, Op, ParticipationDomain, SourceBuffer, SourceRef, Slice, ValueProjection)
from tilesight_for_tilelang.semantics.accesses import validate_value_projection, validate_program_accesses, freeze_slice, access_payload
from tilesight_for_tilelang.semantics.program import _reads, _writes, _mark_carried, _ssa


def fact(name, mode, *, scope="register", storage=None, excluded=None):
    return AccessFact(SourceBuffer(storage or "storage:" + name, scope, "fp32", (8,)), name, mode,
                      ("i",), ("i",), (8,), ParticipationDomain(), "full", "fixture_full_region", 8, 8,
                      initialization_excluded=excluded)


def operation(name, reads=(), output="x", *, kind="elementwise", accumulate=False, actor=None):
    return Op(kind, name, actor=actor, inputs=tuple(reads), output=output, accumulate=accumulate,
              accesses=tuple(fact(n, "read") for n in reads)
              + ((fact(output, "read"),) if accumulate and output not in reads else ())
              + ((fact(output, "write"),) if output else ()))


def test_read_write_projection_uses_only_actual_onchip_facts():
    op = Op("load", "load", dst="x", accesses=(fact("external", "read", scope="global"), fact("x", "write")))
    assert _reads(op) == [] and _writes(op) == ["x"]
    validate_value_projection(op)
    op.inputs = ("invented",)
    with pytest.raises(Refusal, match="ACCESS_FACTS_INCONSISTENT"):
        validate_value_projection(op)
    with pytest.raises(Refusal, match="ACCESS_FACTS_MISSING"):
        _reads(Op("elementwise", "missing", output="x"))
    assert _reads(Op("barrier", "sync")) == []


def test_ssa_snapshots_reads_before_writes_and_preserves_physical_identity():
    first, update, use = operation("first"), operation("update", ("x",)), operation("use", ("x",), "y")
    original = update.accesses
    loop = LoopN("k", 2, 1, body=[first, update, use])
    buffers = {n: Buf(n, "register", (8,), "fp32") for n in ("x", "y")}
    _ssa([loop], buffers)
    assert update.inputs == ("x",) and update.output == "x__v1"
    assert [a.value for a in update.accesses] == ["x", "x__v1"]
    assert use.inputs == ("x__v1",) and _reads(use) == ["x__v1"]
    assert all(a.storage is b.storage and a.normalized_indices == b.normalized_indices
               for a,b in zip(update.accesses, original))


@pytest.mark.parametrize("kind", ["gemm", "reduce"])
def test_implicit_accumulation_does_not_read_an_uninitialized_new_output(kind):
    first, update = operation("first"), operation("update", kind=kind, accumulate=True)
    loop = LoopN("k", 2, 1, body=[first, update])
    with pytest.raises(Refusal, match="TARGET_STATE_VERSION_UNSUPPORTED"):
        _ssa([loop], {"x": Buf("x", "register", (8,), "fp32")})
    assert update.output == "x" and update.accesses[0].value == "x"


def test_first_iteration_exclusion_is_scope_identity_not_predicate_text():
    source = SourceRef(("loop",))
    excluded = InitialWrite(source, "text is not interpreted")
    op = operation("gemm", kind="gemm", accumulate=True)
    op.accesses = tuple(replace(a, initialization_excluded=excluded) if a.mode == "read" else a for a in op.accesses)
    loop = LoopN("k", 3, 1, body=[op], sources=(source,))
    buffers = {"x": Buf("x", "register", (8,), "fp32")}
    _mark_carried([loop], buffers)
    state, = loop.state_dependencies
    assert not state.first_entry_required and state.iteration_distance == 1 and buffers["x"].carried
    loop.sources = (SourceRef(("other",)),)
    with pytest.raises(Refusal, match="STATE_SCOPE_UNSUPPORTED"):
        _mark_carried([loop], buffers)


def test_shared_recurrence_is_recorded_but_not_mislabeled_register_carried():
    op = operation("update", ("x",))
    op.accesses = tuple(replace(a, storage=replace(a.storage, scope="shared.dyn")) for a in op.accesses)
    loop = LoopN("k", 3, 1, body=[op])
    buffers = {"x": Buf("x", "smem", (8,), "fp32")}
    with pytest.raises(Refusal, match="TARGET_STATE_RELATION_UNSUPPORTED"):
        _mark_carried([loop], buffers)
    state, = loop.state_dependencies
    assert state.storage_id == "storage:x" and state.status == "requires_target_proof"
    assert state.first_entry_required and state.iteration_distance == 1 and not buffers["x"].carried


def test_ring_state_is_not_inferred_as_ordinary_shared_recurrence():
    read = operation("consume", ("x",), "y", actor="consumer")
    write = operation("produce", output="x", actor="producer")
    for op in (read, write):
        op.accesses = tuple(replace(a, storage=replace(a.storage, scope="shared.dyn")) if a.value == "x" else a for a in op.accesses)
    loop = LoopN("k", 3, 2, body=[read, write])
    buffers = {"x": Buf("x", "smem", (8,), "fp32", slots=2), "y": Buf("y", "register", (8,), "fp32")}
    _mark_carried([loop], buffers)
    state, = loop.state_dependencies
    assert state.relation == "ring" and state.status == "explicit_ring" and state.iteration_distance is None
    assert not buffers["x"].carried


def test_cross_actor_unproved_state_is_retained_and_refused():
    read, write = operation("consume", ("x",), "y", actor="consumer"), operation("produce", actor="producer")
    loop = LoopN("k", 3, 1, body=[read, write])
    with pytest.raises(Refusal, match="TARGET_STATE_RELATION_UNSUPPORTED"):
        _mark_carried([loop], {n: Buf(n, "register", (8,), "fp32") for n in ("x", "y")})
    assert loop.state_dependencies[0].relation == "cross_actor"


def test_ssa_does_not_merge_distinct_value_families_with_the_same_storage():
    a, b, again = operation("a", output="slot0"), operation("b", output="slot1"), operation("again", output="slot0")
    for op in (a, b, again):
        op.accesses = tuple(replace(access, storage=replace(access.storage, storage_id="same-storage")) for access in op.accesses)
    loop = LoopN("k", 2, 1, body=[a, b, again])
    buffers = {n: Buf(n, "register", (8,), "fp32") for n in ("slot0", "slot1")}
    _ssa([loop], buffers)
    assert b.output == "slot1" and again.output == "slot0__v1"


def test_nested_writer_is_not_lost_by_a_direct_body_scan():
    write = operation("nested_write")
    read = operation("outer_read", ("x",), "y")
    inner = LoopN("j", 2, 1, body=[write])
    outer = LoopN("k", 3, 1, body=[inner, read])
    with pytest.raises(Refusal, match="TARGET_STATE_RELATION_UNSUPPORTED"):
        _mark_carried([outer], {n: Buf(n, "register", (8,), "fp32") for n in ("x", "y")})
    assert outer.state_dependencies[0].relation == "nested_scope"


def projected_load(name="load", value="x"):
    domain = ParticipationDomain(logical_lanes=(("i", 32, "parallel"),))
    source = replace(fact("global", "read", scope="global"), participation=domain,
                     executed_elements=32, normalized_indices=("i // 4",))
    written = replace(fact(value, "write"), storage=SourceBuffer("synthetic:x", "register", "fp32", (8,), synthetic=True),
                      participation=domain)
    producer = Op("load", name, src=Slice("global", (("full",),)), dst=value, accesses=(source, written))
    read = replace(written, mode="read", executed_elements=32,
                   projection=ValueProjection(name, source, freeze_slice(producer.src), (8,)))
    consumer = Op("elementwise", "use_" + name, inputs=(value,), output="y", mapped_inputs=(value,),
                  accesses=(read, fact("y", "write")))
    return producer, consumer


def test_proved_load_projection_preserves_physical_source_and_ssa_output_identity():
    import json
    first, use_first = projected_load("first")
    second, use_second = projected_load("second")
    projection = use_second.accesses[0].projection
    loop = LoopN("k", 2, 1, body=[first, use_first, second, use_second])
    _ssa([loop], {n: Buf(n, "register", (8,), "fp32") for n in ("x", "y")})
    validate_program_accesses(loop.body)
    read = use_second.accesses[0]
    assert read.value == second.dst == "x__v1" and read.projection is projection
    assert read.storage.synthetic and not read.projection.source_access.storage.synthetic
    assert read.executed_elements == 32 and second.accesses[1].executed_elements == 8
    payload = json.loads(json.dumps(access_payload(read)))
    assert payload["projection"]["source_access"]["normalized_indices"] == ["i // 4"]


@pytest.mark.parametrize("fault", ["producer", "other_load", "shape", "domain", "coordinates", "guards", "read_guards", "slice", "value", "source", "missing"])
def test_load_projection_checks_actual_producer_and_domain_not_only_a_proof_tag(fault):
    producer, consumer = projected_load()
    read = consumer.accesses[0]
    projection = read.projection
    others = []
    if fault == "producer":
        projection = replace(projection, producer_op="absent")
    elif fault == "other_load":
        other, _ = projected_load("other")
        others = [other]
        projection = replace(projection, producer_op="other")
    elif fault == "shape":
        projection = replace(projection, logical_shape=(4, 2))
    elif fault == "domain":
        read = replace(read, participation=ParticipationDomain(logical_lanes=(("j", 32, "parallel"),)))
    elif fault == "coordinates":
        read = replace(read, participation=replace(read.participation, coordinate_bindings=(object(),)))
    elif fault == "guards":
        read = replace(read, participation=replace(read.participation, predicate_expressions=(object(),)))
    elif fault == "read_guards":
        read = replace(read, predicate_expressions=(object(),))
    elif fault == "slice":
        projection = replace(projection, source_slice=("global", (("pick", ("bx",)),)))
    elif fault == "value":
        producer.dst = "different_version"
        producer.accesses = (producer.accesses[0], replace(producer.accesses[1], value=producer.dst))
    elif fault == "source":
        projection = replace(projection, source_access=replace(projection.source_access, normalized_indices=("i",)))
    elif fault == "missing":
        projection = None
    consumer.accesses = (replace(read, projection=projection), consumer.accesses[1])
    with pytest.raises(Refusal, match="TARGET_ACCESS_PROJECTION_UNSUPPORTED"):
        validate_program_accesses([producer] + others + [consumer])


def test_projection_slice_and_producer_receive_the_same_proved_grid_split():
    from tilesight_for_tilelang.semantics.program import _apply_splits
    producer, consumer = projected_load()
    producer.src = Slice("global", (("pick", ["bx"]),))
    read = consumer.accesses[0]
    consumer.accesses = (replace(read, projection=replace(read.projection, source_slice=freeze_slice(producer.src))), consumer.accesses[1])
    _apply_splits([producer, consumer], {"bx": ("bx_hi", "bx_lo", 4)})
    validate_program_accesses([producer, consumer])
    assert consumer.accesses[0].projection.source_slice == ("global", (("pick", ("bx_hi", "bx_lo")),))


def test_ssa_versions_are_unique_across_independent_sibling_loop_scopes():
    first = LoopN("a", 2, 1, body=[operation("a1"), operation("a2")])
    second = LoopN("b", 2, 1, body=[operation("b1"), operation("b2")])
    buffers = {"x": Buf("x", "register", (8,), "fp32")}
    _ssa([first, second], buffers)
    assert first.body[-1].output == "x__v1"
    assert second.body[-1].output == "x__v2"
    collision = LoopN("c", 2, 1, body=[operation("c1"), operation("c2")])
    with pytest.raises(Refusal, match="STATE_IDENTITY_UNSUPPORTED"):
        _ssa([collision], {"x": Buf("x", "register", (8,), "fp32"),
                           "x__v1": Buf("x__v1", "register", (8,), "fp32")})


@pytest.mark.parametrize("before", [False, True])
def test_cross_actor_write_order_is_not_itself_a_state_proof(before):
    read = operation("consume", ("x",), "y", actor="consumer")
    write = operation("produce", actor="producer")
    loop = LoopN("k", 3, 1, body=[write, read] if before else [read, write])
    with pytest.raises(Refusal, match="TARGET_STATE_RELATION_UNSUPPORTED"):
        _mark_carried([loop], {n: Buf(n, "register", (8,), "fp32") for n in ("x", "y")})
    assert loop.state_dependencies[0].relation == "cross_actor"


@pytest.mark.parametrize("mismatch", ["threads", "selection", "predicate", "storage"])
@pytest.mark.parametrize("before", [False, True])
def test_state_requires_compatible_future_and_previous_physical_writers(mismatch, before):
    read, write = operation("read", ("x",), "y"), operation("write")
    access = write.accesses[0]
    if mismatch == "threads":
        access = replace(access, participation=ParticipationDomain(physical_threads=(128, 256)))
    elif mismatch == "selection":
        access = replace(access, participation=ParticipationDomain(thread_selection=(0, 256, 2)))
    elif mismatch == "predicate":
        access = replace(access, predicate="p", predicate_expressions=("p",))
    elif mismatch == "storage":
        access = replace(access, storage=replace(access.storage, storage_id="different"))
    write.accesses = (access,)
    loop = LoopN("k", 3, 1, body=[write, read] if before else [read, write])
    buffers = {n: Buf(n, "register", (8,), "fp32") for n in ("x", "y")}
    with pytest.raises(Refusal, match="TARGET_STATE_RELATION_UNSUPPORTED"):
        _mark_carried([loop], buffers)
    assert loop.state_dependencies[0].relation == "participation_scope" and not buffers["x"].carried


def test_full_broadcast_read_can_follow_a_compatible_whole_value_write():
    write, read = operation("write"), operation("read", ("x",), "y")
    read.accesses = tuple(replace(a, participation=ParticipationDomain(logical_lanes=(("j", 32, "parallel"),)),
                                 executed_elements=32) if a.mode == "read" else a for a in read.accesses)
    loop = LoopN("k", 3, 1, body=[write, read])
    _mark_carried([loop], {n: Buf(n, "register", (8,), "fp32") for n in ("x", "y")})
    assert not loop.state_dependencies


@pytest.mark.parametrize("pattern", ["inner_read_outer_write", "inner_rewrite_outer_read", "outer_version_inner_read"])
def test_nested_state_boundaries_do_not_silently_reuse_old_values(pattern):
    if pattern == "inner_read_outer_write":
        body = [LoopN("j", 2, 1, body=[operation("inner_read", ("x",), "y")]), operation("outer_write")]
    elif pattern == "inner_rewrite_outer_read":
        body = [operation("outer_write"), LoopN("j", 2, 1, body=[operation("inner_write1"), operation("inner_write2")]),
                operation("outer_read", ("x",), "y")]
    else:
        body = [operation("outer_write1"), operation("outer_write2"),
                LoopN("j", 2, 1, body=[operation("inner_read", ("x",), "y")])]
    loop = LoopN("k", 3, 1, body=body)
    with pytest.raises(Refusal, match="TARGET_STATE_RELATION_UNSUPPORTED"):
        _mark_carried([loop], {n: Buf(n, "register", (8,), "fp32") for n in ("x", "y")})
    assert any(state.relation == "nested_scope" for state in loop.state_dependencies)


def test_self_contained_nested_value_does_not_require_external_state():
    inner = LoopN("j", 2, 1, body=[operation("initialize"), operation("update", ("x",))])
    outer = LoopN("k", 3, 1, body=[inner])
    buffers = {"x": Buf("x", "register", (8,), "fp32")}
    _mark_carried([outer], buffers)
    _ssa([outer], buffers)
    assert not outer.state_dependencies and inner.body[-1].output == "x__v1"


@pytest.mark.parametrize("following", ["read", "rmw", "nested", "epilogue", "prologue_exit"])
def test_renamed_loop_exit_requires_explicit_cross_scope_value_transfer(following):
    loop = LoopN("k", 2, 1, body=[operation("write1"), operation("write2")])
    read = operation("exit_read", ("x",), "x" if following == "rmw" else "y")
    items = [loop, read]
    if following == "nested":
        items = [loop, LoopN("j", 2, 1, body=[read])]
    elif following == "epilogue":
        loop.epilogue = [read]
        items = [loop]
    elif following == "prologue_exit":
        items = [LoopN("outer", 3, 1, prologue=[loop], body=[read])]
    with pytest.raises(Refusal, match="TARGET_STATE_VERSION_UNSUPPORTED"):
        _ssa(items, {n: Buf(n, "register", (8,), "fp32") for n in ("x", "y")})
    assert loop.state_dependencies[-1].relation == "scope_exit"


def test_full_compatible_overwrite_cancels_old_loop_exit_demand():
    loop = LoopN("k", 2, 1, body=[operation("write1"), operation("write2")])
    overwrite, read = operation("overwrite"), operation("read", ("x",), "y")
    _ssa([loop, overwrite, read], {n: Buf(n, "register", (8,), "fp32") for n in ("x", "y")})
    assert not loop.state_dependencies
    mismatch = LoopN("other", 2, 1, body=[operation("w1"), operation("w2")])
    overwrite.actor = "another_actor"
    with pytest.raises(Refusal, match="TARGET_STATE_VERSION_UNSUPPORTED"):
        _ssa([mismatch, overwrite, read], {n: Buf(n, "register", (8,), "fp32") for n in ("x", "y")})


@needs_tilelang
def test_writer_effective_guard_uses_opaque_boolean_truth_not_printed_text():
    from tilelang import tvm
    from tilesight_for_tilelang.semantics.accesses import full_write_satisfies
    writer, reader = operation("write"), operation("read", ("x",), "y")
    read = reader.accesses[0]
    guard = tvm.tirx.const(True, "bool")
    write = replace(writer.accesses[0], predicate=str(guard), predicate_expressions=(guard,))
    assert full_write_satisfies(reader, read, writer, write)
    assert write.predicate_expressions[0] is guard and write.predicate == str(guard)
    assert not full_write_satisfies(reader, read, writer, replace(write, predicate_expressions=(tvm.tirx.const(False, "bool"),)))
    assert not full_write_satisfies(reader, read, writer, replace(write, predicate_expressions=(str(guard),)))
    p, other = tvm.tirx.Var("p", "bool"), tvm.tirx.Var("p", "bool")
    read = replace(read, predicate="p", predicate_expressions=(p,))
    write = replace(write, predicate="p", predicate_expressions=(other,))
    assert not full_write_satisfies(reader, read, writer, write)
