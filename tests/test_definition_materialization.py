"""Single evaluation, actual value coordinates and ordered target products."""

from collections import Counter

import pytest

from conftest import needs_tilelang, needs_tilesight
from tilesight_for_tilelang.errors import Refusal

pytestmark = needs_tilelang


def prepared(*, family="basic", physical=False, permutation=False, extra=False, source_permutation=False,
             index_alias=False, index_lookup=False, known_values=False):
    from tilelang import tvm
    from test_access_facts import fixture
    from tilesight_for_tilelang.semantics.structure import extract_structure
    from tilesight_for_tilelang.semantics.definitions import DefinitionInventory
    from tilesight_for_tilelang.semantics.materialization import prepare_materialization
    t, walker = fixture()
    n = 256 if physical else 8
    i, tx = t.Var("i", "int32"), t.Var("tx", "int32")
    q = i * 128 + tx if physical else i
    a = t.decl_buffer((n,), "float16" if family == "cast" else "float32", name="a", strides=(1,))
    prelude = []
    read_index = q
    if known_values:
        walker.env.contents[a.data] = ((n,), ("fill", 1.0))
    if index_alias or index_lookup:
        read_index = t.Var("original_index_alias", "int32")
        value = q
        if index_lookup:
            table = t.decl_buffer((n,), "int32", name="indices")
            value = t.BufferLoad(table, [q])
            walker.env.contents[table.data] = ((n,), tuple(range(n)))
        prelude.append(t.Bind(read_index, value))
    s, z = (t.decl_buffer((n,), "float32", scope="shared", name=name) for name in ("s", "z"))
    v, left, right, scalar = (t.Var(name, "float32") for name in ("v", "left", "right", "scalar"))
    load = t.BufferLoad(a, [n - 1 - read_index if source_permutation else read_index])
    raw = load if family in ("load", "load_identity") else t.Cast("float32", load) if family == "cast" else load * 2
    if family in ("two_sqrt", "two_mul", "same_mul"):
        other = t.decl_buffer((n,), "float32", name="other")
        second = load if family == "same_mul" else t.BufferLoad(other, [read_index])
        raw = t.sqrt(load) + t.sqrt(second) if family == "two_sqrt" else load * 2 + second * 2
    if family == "constant":
        raw = t.FloatImm("float32", 2)
    elif family == "parameter":
        raw = scalar
    bindings = [t.Bind(v, raw)]
    lhs, rhs = v + 1, v - 1
    if family in ("aliases", "constant", "parameter"):
        bindings += [t.Bind(left, v), t.Bind(right, left)]
        lhs, rhs = left + load, right - load
    elif family == "diamond":
        bindings += [t.Bind(left, v + 3), t.Bind(right, v - 5)]
        lhs, rhs = left * 7, right * 11
    elif family in ("identity", "load_identity"):
        lhs, rhs = v, v
    elif family == "scalar_store":
        bindings = [t.Bind(v, scalar)]
        lhs, rhs = v, v
    if extra:
        bindings += [t.Bind(left, load + 4)]
        rhs += left
    statements = [*prelude, *bindings, t.BufferStore(s, lhs, [q]),
                  t.BufferStore(z, rhs, [(q % (n // 2)) * 2 + q // (n // 2) if permutation else q])]
    if family == "interleaved":
        statements = [bindings[0], t.BufferStore(s, lhs, [q]),
                      t.Bind(left, v), t.BufferStore(z, left - 1, [q])]
    loop = t.For(i, 0, 2 if physical else n, t.ForKind.SERIAL if physical else t.ForKind.PARALLEL,
                 t.SeqStmt(statements))
    root = extract_structure(t.SeqStmt([t.AllocBuffer(s), t.AllocBuffer(z), loop]))
    inventory = DefinitionInventory(root)
    group = next(node for node in inventory.nodes.values() if node.statement.same_as(loop))
    walker.structure = root
    if physical:
        walker.thread_var, walker.thread_extent = tx, 128
        walker.env.bind_range(tx, tvm.ir.Range.from_min_extent(0, 128))
    definitions, stores = [], []
    with walker._environment(walker.env.fork()):
        walker._flatten(group, None, [], stores, definitions=definitions)
    ownership = inventory.prove(group.source, definitions, stores)
    plan = prepare_materialization(walker, inventory, ownership, definitions, stores, None)
    return walker, plan


def operations(plan):
    return [operation for step in plan.steps for _actor, operation in step.products]


def work(plan):
    result = Counter()
    for op in operations(plan):
        for name, number, _engine in op.ops:
            result[name] += number * plan.shape[0]
    return dict(result)


@pytest.mark.parametrize("family,expected,loads,computes", [
    ("basic", {"mul": 8, "add": 8, "sub": 8}, 1, 3),
    ("diamond", {"mul": 24, "add": 8, "sub": 8}, 1, 5),
    ("identity", {"mul": 8}, 1, 1),
    ("load", {"add": 8, "sub": 8}, 1, 2),
    ("load_identity", {}, 1, 0),
    ("cast", {"convert": 8, "add": 8, "sub": 8}, 1, 3),
])
def test_definition_single_evaluation(family, expected, loads, computes):
    from tilesight_for_tilelang.semantics.accesses import validate_program_accesses
    walker, plan = prepared(family=family)
    ops = operations(plan)
    assert work(plan) == expected
    assert sum(op.kind == "load" for op in ops) == loads
    assert sum(op.kind == "elementwise" for op in ops) == computes
    assert sum(op.kind == "move" for op in ops) == 2
    assert all(op.engine == "ldst" for op in ops if op.kind == "move")
    assert not any(name == "mov" for op in ops for name, _count, _engine in op.ops)
    validate_program_accesses(ops)
    produced = set()
    for op in ops:
        for access in op.accesses:
            if access.mode == "read" and access.storage.synthetic:
                assert access.value in produced
        produced.update(access.value for access in op.accesses if access.mode == "write")


@pytest.mark.parametrize("family", ["aliases", "constant", "parameter"])
def test_aliases_and_inline_roots_have_no_fabricated_work(family):
    walker, plan = prepared(family=family)
    assert not plan.steps[1].products and not plan.steps[2].products
    if family == "aliases":
        assert plan.steps[0].treatment == "compute"
        assert plan.steps[1].treatment == plan.steps[2].treatment == "alias"
    else:
        assert not plan.steps[0].products
        assert all(step.treatment == "inline" for step in plan.steps[:3])
    assert not any("mov" == op[0] for product in operations(plan) for op in product.ops)
    assert all(buffer.origin.synthetic for buffer in walker.bufs.values() if buffer.storage == "register")


def test_materialized_coordinates_are_not_execution_row_major():
    from tilelang import tvm
    walker, plan = prepared(physical=True)
    assert plan.shape == (256,)
    assert [(n, kind) for _v, n, kind in plan.steps[0].lanes] == [(128, "thread"), (2, "serial")]
    tx, c = [var for var, _n, _kind in plan.steps[0].lanes]
    analyzer = tvm.arith.Analyzer()
    assert analyzer.can_prove_equal(plan.coordinates[0], 128 * c + tx)
    assert not analyzer.can_prove_equal(plan.coordinates[0], 2 * tx + c)
    assert work(plan) == {"mul": 256, "add": 256, "sub": 256}
    for op in operations(plan):
        for access in op.accesses:
            assert access.executed_elements == 256
            assert access.footprint_elements == 256
            assert access.normalized_expressions
            assert analyzer.can_prove_equal(access.normalized_expressions[0], plan.coordinates[0])


@pytest.mark.parametrize("kwargs,reason", [
    ({"permutation": True}, "canonical coordinate map"),
    ({"source_permutation": True}, "canonical coordinate map"),
    ({"extra": True}, "unowned nontrivial"),
    ({"family": "scalar_store"}, "no produced register"),
])
def test_unsupported_materialization_is_not_fake_work(kwargs, reason):
    with pytest.raises(Refusal, match=reason):
        prepared(**kwargs)


def test_source_events_keep_definition_before_consumers():
    from tilesight_for_tilelang.semantics.materialization import publish_materialization
    walker, plan = prepared(family="aliases")
    out = []
    publish_materialization(walker, plan, out)
    events = walker._events().events
    assert [event.kind for event in events] == ["binding"] * 3 + ["store"] * 2
    assert [step.record.event_id for step in plan.steps] == list(range(5))
    assert not events[1].products and not events[2].products
    assert len(walker._events()._products) == 5
    assert len(walker._events().bindings([op for _, op in out])) == len(out)
    for step in plan.steps:
        assert all(step.record.source in op.sources for _, op in step.products)
    with pytest.raises(RuntimeError, match="finalized twice"):
        publish_materialization(walker, plan, [])


def test_alias_between_stores_keeps_its_original_position():
    from tilesight_for_tilelang.semantics.materialization import publish_materialization
    walker, plan = prepared(family="interleaved")
    out = []
    publish_materialization(walker, plan, out)
    assert [event.kind for event in walker._events().events] == ["binding", "store", "binding", "store"]
    assert not plan.steps[2].products
    assert work(plan) == {"mul": 8, "add": 8, "sub": 8}


def test_source_index_alias_is_preserved_but_not_counted_as_tile_work():
    walker, plan = prepared(index_alias=True)
    assert not plan.steps[0].products
    load, = [op for op in operations(plan) if op.kind == "load"]
    source = load.accesses[0]
    assert source.indices == ("original_index_alias",)
    assert source.normalized_indices == ("i",)
    assert not source.index_expressions[0].same_as(source.normalized_expressions[0])
    for step in plan.steps:
        for _actor, op in step.products:
            for access in op.accesses:
                assert access.sources == (step.record.source,)
                if access.projection is not None:
                    assert access.projection.source_access is source
    assert work(plan) == {"mul": 8, "add": 8, "sub": 8}


def test_known_index_table_does_not_erase_its_real_load():
    with pytest.raises(Refusal, match="unowned nontrivial"):
        prepared(index_lookup=True)


def test_declared_values_do_not_erase_runtime_input_load_or_arithmetic():
    walker, plan = prepared(known_values=True)
    assert sum(op.kind == "load" for op in operations(plan)) == 1
    assert work(plan) == {"mul": 8, "add": 8, "sub": 8}


@pytest.mark.parametrize("family,root_work,loads", [
    ("two_sqrt", {"sqrt": 2, "add": 1}, 2),
    ("two_mul", {"fma": 1, "mul": 1}, 2),
    ("same_mul", {"add": 1, "mul": 1}, 1),
])
def test_work_cse_uses_physical_read_identity(family, root_work, loads):
    walker, plan = prepared(family=family)
    root = [op for _actor, op in plan.steps[0].products]
    assert sum(op.kind == "load" for op in root) == loads
    compute, = [op for op in root if op.kind == "elementwise"]
    assert {name: count for name, count, _engine in compute.ops} == root_work
    assert len(compute.inputs) == loads
    for op in root:
        if op.kind == "load":
            assert op.accesses[0].storage.data is not None
            assert op.accesses[0].indices == ("i",)


@needs_tilesight
@pytest.mark.parametrize("family", ["identity", "cast", "load_identity"])
def test_public_builder_prices_only_real_products(family):
    from tilesight_for_tilelang.semantics.contracts import Program
    from tilesight_for_tilelang.emit import emit_program
    from tilesight_for_tilelang import backend
    walker, plan = prepared(family=family)
    # This test exercises the public emitter, not a private Builder override.
    import inspect
    assert "_record" not in inspect.getsource(emit_program)
    program = Program(grid={"x": 1}, threads=32, tensors=walker.tensors, buffers=walker.bufs,
                      items=operations(plan), actors=(), warp_specialized=False)
    ts = backend.load()
    emitted = emit_program(program, ts.sight, residency=1)
    sites = emitted.program.op_sites()
    assert len(sites) == len(operations(plan))  # no implicit representation casts
    assert len(emitted.sources) == len(sites)
    assert all(source.source_nodes for source in emitted.sources)
    result = backend.analyze(ts, emitted.program, backend.arch(ts))
    trace = {entry.op_id: entry for entry in result.regions["main"].groups[0].completion_trace}
    for before, after in zip(operations(plan), operations(plan)[1:]):
        assert trace[after.name].start_s + 1e-20 >= trace[before.name].start_s + trace[before.name].completion_latency_s
    stores = [site.op for site in sites if isinstance(site.op, ts.sight.Store)]
    assert len(stores) == 2
    for store in stores:
        measured = result.ops["main/" + store.op_id]
        assert measured.executed_bytes == 32
        assert measured.traffic_total.value("smem_write_bytes") == 32
        assert all(dict(cost.service_s)["smem"] > 0 for cost in measured.cost_groups)


@needs_tilesight
def test_actual_batchnorm_producer_is_materialized_before_selected_read_refusal():
    from tools.tileops_cases.core import load_suite, build_source
    from tilesight_for_tilelang.capture import capture
    from tilesight_for_tilelang.semantics.analyze import _Walker
    from tilesight_for_tilelang.semantics.definitions import DefinitionInventory
    from tilesight_for_tilelang.semantics.materialization import prepare_materialization, publish_materialization
    from tilesight_for_tilelang.semantics.contracts import Program
    from tilesight_for_tilelang.emit import emit_program
    from tilesight_for_tilelang import backend

    class ObservedWalker(_Walker):
        def _parallel(self, loop, actor, out, *, validated=False):
            inventory = DefinitionInventory(self.structure)
            if not inventory.candidates(loop.source):
                return super()._parallel(loop, actor, out, validated=validated)
            definitions, stores = [], []
            with self._environment(self.env.fork()):
                self._flatten(loop, None, [], stores, actor, validated=validated, definitions=definitions)
            ownership = inventory.prove(loop.source, definitions, stores)
            plan = prepare_materialization(self, inventory, ownership, definitions, stores, actor)
            publish_materialization(self, plan, out)
            self.producer = operations(plan)

    suite, _snapshot = load_suite()
    case = next(c for c in suite["cases"] if c["id"] == "batchnorm-infer-f16-c256-s8192")
    jit, prim = build_source(case)
    cap = capture(prim, target_arch="sm_90a", pass_configs=dict(getattr(jit, "pass_configs", None) or {}))
    walker = ObservedWalker(cap.planned, cap, {})
    with pytest.raises(Refusal, match="ACCESS_REGION_UNSUPPORTED.*full on-chip address coverage"):
        walker.walk()
    ops = walker.producer
    assert Counter(op.kind for op in ops) == {"load": 4, "elementwise": 2, "move": 2}, [
        (op.kind, op.name, op.inputs, op.ops) for op in ops]
    assert sum(count * 256 for op in ops for name, count, _engine in op.ops if name == "sqrt") == 256
    assert sum(count * 256 for op in ops for name, count, _engine in op.ops if name == "div") == 256
    for op in ops:
        assert all(a.executed_elements == a.footprint_elements == 256 for a in op.accesses)
        assert all(a.normalized_expressions for a in op.accesses)
    program = Program({"x": 2048}, 128, walker.tensors, walker.bufs, ops, (), False)
    ts = backend.load()
    emitted = emit_program(program, ts.sight, residency=1)
    assert len(emitted.program.op_sites()) == 8
    result = backend.analyze(ts, emitted.program, backend.arch(ts))
    for op in ops:
        record = result.ops["main/" + op.name]
        if op.kind in ("load", "move"):
            assert record.executed_bytes == 1024 * 2048
        if op.kind == "move":
            assert record.traffic_total.value("smem_write_bytes") == 1024 * 2048
