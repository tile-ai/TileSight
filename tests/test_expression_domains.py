"""Lazy prefix reads: evaluation, source provenance and target projections."""

import pytest

from conftest import needs_tilelang, needs_tilesight
from test_access_facts import fixture
from tilesight_for_tilelang.errors import Refusal
from tilesight_for_tilelang.semantics.expression_domains import ExpressionDomains

pytestmark = needs_tilelang


def setup():
    from tilelang import tvm
    t, walker = fixture()
    i = t.Var("i", "int32")
    walker.env.bind_range(i, tvm.ir.Range.from_min_extent(0, 256))
    a = t.decl_buffer((64,), "float16", name="a")
    return t, walker, i, a, [(i, 256, "parallel")]


def lazy(t, condition, yes, no):
    return t.call_intrin(yes.dtype, "tirx.if_then_else", condition, yes, no)


def prefix(t, i, a, stop=64):
    return lazy(t, i < stop, t.Cast("float32", t.BufferLoad(a, [i])), t.FloatImm("float32", 0))


def run(walker, t, i, value, *, prelude=()):
    from tilesight_for_tilelang.semantics.structure import extract_structure
    target = t.decl_buffer((256,), "float32", name="target", scope="local.fragment")
    store = t.BufferStore(target, value, [i])
    body = t.SeqStmt([*prelude, store]) if prelude else store
    output = []
    walker._parallel(extract_structure(t.For(i, 0, 256, t.ForKind.PARALLEL, body)), None, output)
    return [op for _, op in output]


def test_prefix_compacts_only_the_read_and_preserves_full_output():
    from tilesight_for_tilelang.semantics.accesses import validate_program_accesses
    t, w, i, a, _lanes = setup()
    original = w.env
    operations = run(w, t, i, prefix(t, i, a))
    assert w.env is original and int(w.env.ranges[i].extent) == 256
    load, compute = operations
    assert (load.kind, compute.kind) == ("load", "elementwise")
    assert w.bufs[load.dst].shape == (64,)
    assert w.bufs[compute.output].shape == (256,)
    assert compute.inputs == compute.mapped_inputs == (load.dst,)
    assert dict((name, weight) for name, weight, _ in compute.ops) == {"convert": .25, "cmp": 1, "select": 1}
    source = load.accesses[0]
    assert source.executed_elements == source.footprint_elements == 64
    assert source.predicate == "i < 64"
    assert source.participation.logical_lanes == (("i", 64, "parallel"),)
    assert compute.accesses[0].projection.source_access is source
    assert compute.accesses[-1].executed_elements == 256
    validate_program_accesses(operations)


def test_actual_two_select_pattern_counts_each_domain():
    t, w, i, a, _lanes = setup()
    x = prefix(t, i, a)
    flag = lazy(t, x != 0, t.FloatImm("float32", 1), t.FloatImm("float32", 0))
    target = t.decl_buffer((256,), "float32", name="old", scope="local.fragment")
    value = t.Min(t.BufferLoad(target, [i]), flag)
    compute = run(w, t, i, value)[-1]
    assert dict((n, count * 256) for n, count, _ in compute.ops) == {
        "convert": 64, "cmp": 512, "select": 512, "min": 256}


@pytest.mark.parametrize("constant", [False, True])
def test_eager_select_never_proves_an_invalid_read(constant):
    t, w, i, a, _lanes = setup()
    condition = t.IntImm("bool", 0) if constant else i < 64
    value = t.Select(condition, t.Cast("float32", t.BufferLoad(a, [i])), t.FloatImm("float32", 0))
    with pytest.raises(Refusal, match="TARGET_ACCESS_PREDICATE_UNSUPPORTED"):
        run(w, t, i, value)


def test_unguarded_occurrence_cannot_borrow_another_occurrence_guard():
    t, w, i, a, _lanes = setup()
    with pytest.raises(Refusal, match="TARGET_ACCESS_PREDICATE_UNSUPPORTED"):
        run(w, t, i, prefix(t, i, a) + t.Cast("float32", t.BufferLoad(a, [i])))


def test_interval_union_cse_and_full_domain_reuse():
    from tilesight_for_tilelang.semantics.operations import _count_ops
    t, w, i, a, lanes = setup()
    b = t.decl_buffer((256,), "float32", name="b")
    term = t.BufferLoad(b, [i]) * 2
    zero = t.FloatImm("float32", 0)
    value = prefix(t, i, a) + lazy(t, i < 32, term, zero) + lazy(t, i < 64, term, zero)
    domains = ExpressionDomains(value, lanes, w.env)
    assert domains.weight(term) == .25
    operations = run(w, t, i, value)
    assert dict((n, c) for n, c, _ in operations[-1].ops)["mul"] == .25
    full = value + term
    domains = ExpressionDomains(full, lanes, w.env)
    assert domains.weight(term) == 1
    assert dict((n, c) for n, c, _ in _count_ops(full, w.env, evaluation=domains)[0])["mul"] == 1


def test_nested_guard_and_constant_lazy_arm():
    t, w, i, a, lanes = setup()
    value = lazy(t, i < 128, prefix(t, i, a, 32), t.FloatImm("float32", 0))
    load = ExpressionDomains(value, lanes, w.env).unique(reads=True)[0]
    assert ExpressionDomains(value, lanes, w.env).weight(load) == .125
    assert run(w, t, i, value)[0].accesses[0].executed_elements == 32
    invalid = t.Cast("float32", t.BufferLoad(a, [i + 999]))
    live = lazy(t, t.IntImm("bool", 1), prefix(t, i, a), invalid)
    assert run(w, t, i, live)[0].accesses[0].executed_elements == 64


@pytest.mark.parametrize("kind", ["suffix", "data", "two_axes", "on_chip"])
def test_unproved_or_out_of_scope_domains_refuse(kind):
    from tilelang import tvm
    t, w, i, a, lanes = setup()
    zero = t.FloatImm("float32", 0)
    value = prefix(t, i, a)
    if kind == "suffix":
        value = lazy(t, i >= 192, t.Cast("float32", t.BufferLoad(a, [i - 192])), zero)
    elif kind == "data":
        q = t.Var("q", "int32")
        value = lazy(t, q < 2, t.Cast("float32", t.BufferLoad(a, [i])), zero)
    elif kind == "two_axes":
        j = t.Var("j", "int32")
        w.env.bind_range(j, tvm.ir.Range.from_min_extent(0, 256))
        lanes.append((j, 256, "parallel"))
        value = lazy(t, t.And(i < 64, j < 64), t.Cast("float32", t.BufferLoad(a, [i])), zero)
        domains = ExpressionDomains(value, lanes, w.env)
        with pytest.raises(Refusal, match="EXPRESSION_DOMAIN_UNSUPPORTED"):
            domains.read_projection(domains.unique(reads=True)[0])
        return
    else:
        b = t.decl_buffer((256,), "float32", name="b", scope="shared")
        value = value + lazy(t, i < 64, t.BufferLoad(b, [i]), zero)
    original = w.env
    with pytest.raises(Refusal):
        run(w, t, i, value)
    assert w.env is original and int(w.env.ranges[i].extent) == 256


@pytest.mark.parametrize("kind", ["load", "cast", "arithmetic", "private_scalar", "dead"])
def test_definition_before_guard_cannot_be_moved_into_the_guard(kind):
    t, w, i, a, _lanes = setup()
    term = t.Cast("float32", t.BufferLoad(a, [i])) if kind in ("load", "cast") else t.Cast("float32", i * 2)
    var = t.Var("cached", "float32")
    prelude = [t.Bind(var, term)]
    if kind == "private_scalar":
        scalar = t.decl_buffer((1,), "float32", name="cached", scope="local.var")
        prelude = [t.BufferStore(scalar, term, [0])]
        var = t.BufferLoad(scalar, [0])
    condition = t.IntImm("bool", 0) if kind == "dead" else i < 64
    value = prefix(t, i, a) + lazy(t, condition, var, t.FloatImm("float32", 0))
    # Float private data is already materialized as an operation; its guarded
    # on-chip read is rejected by the separate target gate, not substituted.
    code = "TARGET_ACCESS_PREDICATE_UNSUPPORTED" if kind == "private_scalar" else "EXPRESSION_DEFINITION_UNSUPPORTED"
    with pytest.raises(Refusal, match=code):
        run(w, t, i, value, prelude=prelude)


def test_definition_with_its_own_guard_keeps_its_evaluation_domain():
    t, w, i, a, _lanes = setup()
    var = t.Var("cached", "float32")
    operations = run(w, t, i, var + 1, prelude=[t.Bind(var, prefix(t, i, a))])
    assert operations[0].accesses[0].executed_elements == 64


def test_definition_scope_cannot_move_across_temporal_or_actor_boundaries():
    t, w, i, a, lanes = setup()
    var = t.Var("cached", "float32")
    w.env.bind_value(var, prefix(t, i, a), evaluation_scope=("outer", 128))
    domains = ExpressionDomains(w.env.subst(var, preserve_evaluation=True), lanes, w.env)
    with pytest.raises(Refusal, match="EXPRESSION_DEFINITION_UNSUPPORTED"):
        domains.validate_definitions(w.env.definition_refs(var), ("inner", 256))


def test_substituted_private_scalar_keeps_its_definition_witness():
    t, w, i, a, lanes = setup()
    scalar = t.decl_buffer((1,), "int32", name="state", scope="local.var")
    w.env.assign_scalar(scalar, i * 2, evaluation_scope=("same",))
    raw = prefix(t, i, a) + lazy(t, i < 64, t.Cast("float32", t.BufferLoad(scalar, [0])), t.FloatImm("float32", 0))
    value = w.env.subst(raw, preserve_evaluation=True)
    with pytest.raises(Refusal, match="EXPRESSION_DEFINITION_UNSUPPORTED"):
        ExpressionDomains(value, lanes, w.env).validate_definitions(w.env.definition_refs(raw), ("same",))


@pytest.mark.parametrize("distinct", [False, True])
def test_branch_merge_cannot_erase_definition_work_by_simplifying_to_literal(distinct):
    t, w, i, a, lanes = setup()
    scalar = t.decl_buffer((1,), "int32", name="state", scope="local.var")
    b = t.decl_buffer((1,), "int32", name="bad")
    term = t.Select(t.IntImm("bool", 0), t.BufferLoad(b, [999]), t.IntImm("int32", 0))
    w.env.assign_scalar(scalar, term, evaluation_scope=("same",))
    yes, no = w.env.fork(), w.env.fork()
    if distinct:
        no.assign_scalar(scalar, term, evaluation_scope=("same",))
    w.env.merge_branches(i < 128, yes, no)
    raw = prefix(t, i, a) + t.Cast("float32", t.BufferLoad(scalar, [0]))
    value = w.env.subst(raw, preserve_evaluation=True)
    assert w.env.definition_refs(raw)
    with pytest.raises(Refusal, match="EXPRESSION_DEFINITION_UNSUPPORTED"):
        ExpressionDomains(value, lanes, w.env).validate_definitions(w.env.definition_refs(raw), ("same",))


def test_load_predicate_cannot_hide_an_eager_invalid_read():
    t, w, i, a, _lanes = setup()
    b = t.decl_buffer((1,), "int32", name="bad")
    invalid = t.BufferLoad(b, [999])
    load = t.BufferLoad(a, [i], predicate=t.EQ(invalid, invalid))
    value = lazy(t, i < 64, t.Cast("float32", load), t.FloatImm("float32", 0))
    with pytest.raises(Refusal, match="EXPRESSION_DOMAIN_UNSUPPORTED.*load predicates"):
        run(w, t, i, value)


@pytest.mark.parametrize("known_content", [False, True])
def test_substitution_cannot_hide_predicate_reads(known_content):
    t, w, i, a, _lanes = setup()
    buffer = t.decl_buffer((1,), "int32", name="value", scope="global" if known_content else "local.var")
    if known_content:
        w.env.contents[buffer.data] = ((1,), ("fill", 0))
    else:
        w.env.assign_scalar(buffer, t.IntImm("int32", 0), evaluation_scope=("same",))
    b = t.decl_buffer((1,), "int32", name="bad")
    invalid = t.BufferLoad(b, [999])
    raw = t.BufferLoad(buffer, [0], predicate=t.EQ(invalid, invalid))
    with pytest.raises(Refusal, match="SCALAR_STATE_UNSUPPORTED.*load predicate"):
        w.env.subst(raw, preserve_evaluation=True)


def test_known_content_cannot_hide_original_out_of_bounds_access():
    t, w, _i, _a, _lanes = setup()
    buffer = t.decl_buffer((1,), "int32", name="value")
    w.env.contents[buffer.data] = ((1,), ("fill", 0))
    with pytest.raises(Refusal, match="SCALAR_STATE_UNSUPPORTED.*original load bounds"):
        w.env.subst(t.BufferLoad(buffer, [999]), preserve_evaluation=True)


def test_weighted_fma_subtracts_only_the_guarded_multiply():
    from tilesight_for_tilelang.semantics.operations import _count_ops
    t, w, i, a, lanes = setup()
    x = t.Cast("float32", t.BufferLoad(a, [i]))
    value = lazy(t, i < 64, x * 2 + 1, t.FloatImm("float32", 0))
    counts = dict((n, c) for n, c, _ in _count_ops(value, w.env, evaluation=ExpressionDomains(value, lanes, w.env))[0])
    assert counts.get("mul", 0) == 0 and counts["fma"] == .25


@pytest.mark.parametrize("dead_guard", ["constant", "nested"])
def test_dead_edges_do_not_suppress_fma(dead_guard):
    from tilesight_for_tilelang.semantics.operations import _count_ops
    t, w, i, a, lanes = setup()
    mul = t.Cast("float32", t.BufferLoad(a, [i])) * 2
    zero = t.FloatImm("float32", 0)
    live = lazy(t, i < 64, mul + 1, zero)
    dead = lazy(t, t.IntImm("bool", 0), mul + 2, zero) if dead_guard == "constant" else (
        lazy(t, i >= 128, lazy(t, i < 64, mul + 2, zero), zero))
    value = live + dead
    counts = dict((n, c) for n, c, _ in _count_ops(value, w.env, evaluation=ExpressionDomains(value, lanes, w.env))[0])
    assert counts.get("mul", 0) == 0 and counts["fma"] == .25


def test_lexical_scope_does_not_invent_unavailable_parameter_witness():
    from tilesight_for_tilelang.semantics.context import ExpressionContext
    t, _w, _i, _a, _lanes = setup()
    var = t.Var("parameter", "int32")
    env = ExpressionContext({var: 64})
    with env.lexical_scope():
        pass
    assert var not in env.definitions and not env.definition_refs(var)


def test_simple_accumulation_excludes_accumulator_from_terms_inputs():
    from tilesight_for_tilelang.semantics.structure import extract_structure
    t, w, i, a, _lanes = setup()
    accumulator = t.decl_buffer((1,), "float32", scope="local.fragment", name="accumulator")
    value = t.BufferLoad(accumulator, [0]) + prefix(t, i, a)
    statement = t.For(i, 0, 256, t.ForKind.PARALLEL, t.BufferStore(accumulator, value, [0]))
    output = []
    w._parallel(extract_structure(statement), None, output)
    load, terms, reduce = [op for _, op in output]
    assert terms.inputs == (load.dst,)
    assert dict((n, count) for n, count, _ in terms.ops) == {"cmp": 1, "convert": .25, "select": 1}
    assert reduce.kind == "reduce" and reduce.accumulate
    assert reduce.inputs == (terms.output,)
    assert any(a.mode == "read" and a.value == reduce.output for a in reduce.accesses)


def test_conditional_accumulation_requires_separate_terms_domain_proof():
    from tilesight_for_tilelang.semantics.structure import extract_structure
    t, w, i, a, _lanes = setup()
    accumulator = t.decl_buffer((1,), "float32", scope="local.fragment", name="accumulator")
    old = t.BufferLoad(accumulator, [0])
    value = lazy(t, i < 128, old + prefix(t, i, a), old)
    statement = t.For(i, 0, 256, t.ForKind.PARALLEL, t.BufferStore(accumulator, value, [0]))
    with pytest.raises(Refusal, match="EXPRESSION_DOMAIN_UNSUPPORTED.*implicit accumulation"):
        w._parallel(extract_structure(statement), None, [])


@needs_tilesight
@pytest.mark.parametrize("case_id", ["all-edge-f16-2x8192x64", "any-edge-f16-2x8192x64", "count_nonzero-edge-f16-2x8192x64"])
def test_fixed_catalog_guarded_reads_reach_public_analysis(case_id):
    from collections import Counter
    from tools.tileops_cases.core import load_suite, build_source, profile_case
    from tilesight_for_tilelang.semantics.provenance import semantic_nodes
    from tilesight_for_tilelang.semantics.contracts import LoopN, Op
    suite, _snapshot = load_suite()
    case = next(c for c in suite["cases"] if c["id"] == case_id)
    jit, prim = build_source(case)
    profile = profile_case(case, jit, prim)
    assert profile.status == "complete", profile.refusal
    ops = [op for op in semantic_nodes(profile.program.items) if isinstance(op, Op)]
    load, = [op for op in ops if op.kind == "load"]
    terms, = [op for op in ops if op.kind == "elementwise" and load.dst in op.inputs]
    assert terms.inputs == (load.dst,), "the old accumulator is not a term input"
    # Captures stay at their source evaluation point. The leading reduction
    # remains a two-iteration loop, not a fused 2x256 temporary/reduction.
    loop, = [n for n in semantic_nodes(profile.program.items) if isinstance(n, LoopN)]
    assert loop.trips == 2 and load in loop.body and terms in loop.body
    assert profile.program.buffers[load.dst].shape == (64,)
    assert profile.program.buffers[terms.output].shape == (256,)
    assert load.accesses[0].executed_elements == 64
    assert load.accesses[0].predicate == "j < 64"
    predicate, = [op for op in loop.body if terms.output in op.inputs]
    update, = [op for op in loop.body if predicate.output in op.inputs]
    assert predicate.inputs == (terms.output,)
    assert update.output in update.inputs
    assert any(d.reader == update.name and d.writers == (update.name,)
               and d.iteration_distance == 1 and d.first_entry_required
               for d in loop.state_dependencies)
    emitted = {site.op.op_id: site.op for site in profile.emitted.program.op_sites()}
    assert emitted[terms.name].reads == (load.dst,)
    assert emitted[predicate.name].reads == (terms.output,)
    assert set(emitted[update.name].reads) == {predicate.output, update.output}
    work = Counter()
    for operation in (terms, predicate):
        for op in emitted[operation.name].spec.operations:
            work[op.op_class] += op.count * loop.trips
    assert dict(work) == {
        "convert": 128, "cmp": 1024, "select": 1024}
    reductions = [op for op in ops if op.kind == "reduce"]
    assert len(reductions) == 1
    assert reductions[0].inputs == (update.output,)
    assert emitted[reductions[0].name].spec.reduction_axes[0].extent == 256
    report = profile.payload()
    load_report, = [op for op in report["ops"] if op["kind"] == "load"]
    assert load_report["executed_bytes"] == 8192 * 2 * 64 * 2
    assert load_report["count"] == 8192 * 2
    assert load_report["traffic"]["ddr_read_bytes"] == 8192 * 2 * 64 * 2
    assert profile.estimate.kernel_body_s > 0


@pytest.mark.parametrize("alias", [False, True])
def test_one_guarded_binding_cannot_be_reemitted_for_multiple_stores(alias):
    from tilesight_for_tilelang.semantics.structure import extract_structure
    t, w, i, a, _lanes = setup()
    var, other = t.Var("cached", "float32"), t.Var("alias", "float32")
    left, right = [t.decl_buffer((256,), "float32", scope="local.fragment", name=n) for n in ("left", "right")]
    body = [t.Bind(var, prefix(t, i, a))]
    if alias:
        body.append(t.Bind(other, var + 0))
    body.extend([t.BufferStore(left, var + 1, [i]), t.BufferStore(right, (other if alias else var) + 2, [i])])
    statement = t.For(i, 0, 256, t.ForKind.PARALLEL, t.SeqStmt(body))
    with pytest.raises(Refusal, match="EXPRESSION_DEFINITION_UNSUPPORTED.*multiple"):
        w._parallel(extract_structure(statement), None, [])


@pytest.mark.parametrize("guarded_first", [False, True])
def test_guarded_and_legacy_consumers_cannot_share_a_definition(guarded_first):
    from tilesight_for_tilelang.semantics.structure import extract_structure
    t, w, i, a, _lanes = setup()
    var = t.Var("cached", "float32")
    b = t.decl_buffer((256,), "float32", name="b")
    left, right = [t.decl_buffer((256,), "float32", scope="local.fragment", name=n) for n in ("left", "right")]
    guarded, ordinary = prefix(t, i, a) + var, var + 2
    values = (guarded, ordinary) if guarded_first else (ordinary, guarded)
    body = t.SeqStmt([t.Bind(var, t.BufferLoad(b, [i]) * 2),
                     t.BufferStore(left, values[0], [i]), t.BufferStore(right, values[1], [i])])
    with pytest.raises(Refusal, match="EXPRESSION_DEFINITION_UNSUPPORTED.*multiple"):
        w._parallel(extract_structure(t.For(i, 0, 256, t.ForKind.PARALLEL, body)), None, [])


def test_repeated_binding_use_in_one_consumer_is_counted_once():
    t, w, i, a, _lanes = setup()
    var = t.Var("cached", "float32")
    ops = run(w, t, i, var + var, prelude=[t.Bind(var, prefix(t, i, a))])
    assert sum(op.accesses[0].executed_elements for op in ops if op.kind == "load") == 64


@pytest.mark.parametrize("guarded_first", [False, True])
@pytest.mark.parametrize("use", ["call", "condition", "address", "predicate"])
def test_non_elementwise_definition_use_excludes_guarded_reuse(guarded_first, use):
    from tilesight_for_tilelang.semantics.contracts import SourceRef, StatementNode
    t, w, i, a, _lanes = setup()
    var = t.Var("cached", "int32")
    w.env.bind_value(var, i * 2, evaluation_scope=w._evaluation_scope(None))
    refs = w.env.definition_refs(var)

    def external():
        if use == "address" or use == "predicate":
            target = t.decl_buffer((256,), "float32", scope="local.fragment")
            store = t.BufferStore(target, t.FloatImm("float32", 0), [var if use == "address" else i],
                                  predicate=var >= 0 if use == "predicate" else None)
            w._check_store(store, None)
        else:
            stmt = t.Evaluate(var) if use == "call" else t.IfThenElse(var >= 0, t.Evaluate(0), None)
            node = StatementNode("evaluate" if use == "call" else "branch", SourceRef(("external",)), stmt)
            w._validate_site(node, None)

    if guarded_first:
        w._definition_consumers().observe(refs, guarded=True)
        with pytest.raises(Refusal, match="EXPRESSION_DEFINITION_UNSUPPORTED.*non-elementwise"):
            external()
    else:
        external()
        with pytest.raises(Refusal, match="EXPRESSION_DEFINITION_UNSUPPORTED.*non-elementwise"):
            w._definition_consumers().observe(refs, guarded=True)
