"""WS structure and protocol consumers share the exact recursive invocation tree."""
from dataclasses import replace

import pytest
from conftest import example_request, needs_tilelang, needs_tilesight
from test_vocabulary_adapter import collect, forbid_old_visitor, nodes
from tilesight_for_tilelang.entry import resolve
from tilesight_for_tilelang.capture import capture
from tilesight_for_tilelang.semantics.analyze import _Walker
from tilesight_for_tilelang.semantics.contracts import LoopN
from tilesight_for_tilelang.semantics.dependencies.ordinary_input import aggregate_element_work
from tilesight_for_tilelang.semantics.recursive_program import lower_program, _consumable_branch

pytestmark = needs_tilelang


def intake(name):
    request = example_request(name)
    resolved = resolve(request)
    captured = capture(resolved.prim_func, target_arch=request.target_arch,
                       pass_configs=dict(resolved.pass_configs))
    walker = _Walker(captured.planned, captured, request.bindings)
    forbid_old_visitor(walker)
    adapter, source = collect(walker, walker.structure.statement)
    aggregation = aggregate_element_work(source)
    lowered = lower_program(source, aggregation, adapter)
    return request, captured, adapter, source, aggregation, lowered


@pytest.fixture(scope='module', params=['gemm', 'gqa'])
def real(request):
    return request.param, intake(request.param)


def test_exact_role_loops_products_and_pending_protocols(real):
    name, (_, _, adapter, source, _, lowered) = real
    assert not lowered.gaps
    assert len(lowered.product_keys) == len(source.originals) == (6 if name == 'gemm' else 65)
    loops = [(role, loop) for role, loop in lowered.walked if isinstance(loop, LoopN)]
    assert [(role, loop._start, loop.trips) for role, loop in loops] == (
        [((0, 128), 0, 128), ((128, 256), 0, 128)] if name == 'gemm' else
        [((256, 288), 0, 64), ((0, 128), 1, 63), ((128, 256), 1, 63)])
    assert {id(o.neutral) for o in lowered.loop_occurrences} == {id(loop) for _, loop in loops}
    events = adapter.vocabulary._events().events
    assert set(lowered.pending_effects) == {(e.event_id, i) for e in events for i in range(len(e.effects))}
    assert len(lowered.pending_effects) == (8 if name == 'gemm' else 43)
    assert len({b.binding_event for b in lowered.bindings}) == (4 if name == 'gemm' else 2)
    assert set(e.event_id for e in lowered.events) | {k[0] for k in lowered.product_keys} | {
        k[0] for k in lowered.pending_effects} == {e.event_id for e in events}
    assert all(o.actor is None for o in source.originals.values())


def test_branch_consumption_checks_domains_not_product_presence(real):
    _, (_, _, _, source, _, _) = real
    branch = next(n for n in nodes(source.root) if n.kind == 'branch' and
                  len([c for _, c in n.children if not c.domain.empty]) == 2)
    assert _consumable_branch(branch)
    # Removing an executable arm is not a complete partition.
    assert not _consumable_branch(replace(branch, children=branch.children[:1]))
    # Equal ranges overlap; they do not cover the parent as a disjoint union.
    assert not _consumable_branch(replace(branch, children=(branch.children[0], branch.children[0])))


@needs_tilesight
def test_real_ws_normalization_protocols_and_analysis_migration_reference_probe(real):
    from tilesight_for_tilelang import backend
    from tilesight_for_tilelang.emit import emit_program
    from tilesight_for_tilelang.translate import translate
    from tilesight_for_tilelang.semantics.dependencies.queue_input import interpret_queues
    name, (request, captured, adapter, source, _, lowered) = real
    assert not lowered.gaps
    neutral = lowered.prepare(captured, adapter)
    neutral.queue_interpretation = interpret_queues(adapter.vocabulary.structure,
        adapter.vocabulary.env.fork(), adapter.vocabulary._events(), source=source)
    reference = translate(captured, request.bindings)
    assert neutral.actors == reference.actors
    assert neutral.grid == reference.grid and neutral.threads == reference.threads
    assert neutral.items[0].trips == reference.items[0].trips == (128 if name == 'gemm' else 64)
    assert len(neutral.reroll_candidates) == len(reference.reroll_candidates)
    ts = backend.load()
    new, old = [emit_program(p, ts.sight, residency=1, mechanisms=captured.device.mechanisms)
                for p in (neutral, reference)]
    assert not lowered.protocol_gaps(new)
    # This probe compares existing behavior, not complete WS admission. The
    # separate ordinary/physical consumer is still pending before public cutover.
    assert neutral.ordinary_interpretation is None
    assert new.ordinary.gaps == ('ordinary_source_not_interpreted',)
    expected = {(r.source, r.target, r.distance) for r in old.protocol.relations}
    actual = {(r.source, r.target, r.distance) for r in new.protocol.relations}
    assert actual == expected
    a, b = [backend.analyze(ts, e.program, backend.arch(ts)) for e in (new, old)]
    def work(result):
        return {key: (o.kind, o.count, o.useful_flops, o.executed_bytes, o.traffic_total)
                for key, o in result.ops.items()}
    assert work(a) == work(b)
    assert a.launch('main').kernel_body_s == b.launch('main').kernel_body_s > 0


def test_pending_effects_require_target_coverage(real):
    from types import SimpleNamespace
    _, (_, _, _, _, _, lowered) = real
    assert 'recursive_effect_coverage_not_exact' in lowered.protocol_gaps(SimpleNamespace(protocol=None))


@pytest.mark.parametrize('mutation', ['missing_buffer', 'unknown', 'aliased_buffer'])
def test_control_load_consumer_requires_recursive_scalar_identity(real, mutation):
    from tilelang import tvm
    _, (_, _, adapter, source, _, _) = real
    binding = next(n for n in nodes(source.root) if n.kind == 'binding' and n.binding_output)
    loads = []
    tvm.tirx.stmt_functor.post_order_visit(binding.syntax.statement.value,
        lambda e: loads.append(e) if isinstance(e, tvm.tirx.BufferLoad) else None)
    load = loads[0]
    context = binding.domain.expression_context.fork()
    if mutation == 'missing_buffer':
        context.scalar_buffers.pop(load.buffer.data)
    elif mutation == 'unknown':
        context.unknown_loads[load.buffer.data] = 'unresolved control state'
    else:
        context.scalar_buffers[load.buffer.data] = tvm.tirx.decl_buffer(
            load.buffer.shape, load.buffer.dtype, data=load.buffer.data, scope='local.var')
    def rewrite(node):
        if node is binding:
            return replace(node, domain=replace(node.domain, expression_context=context))
        return replace(node, children=tuple((role, rewrite(child)) for role, child in node.children))
    changed = replace(source, root=rewrite(source.root))
    lowered = lower_program(changed, aggregate_element_work(changed), adapter)
    assert 'recursive_binding_not_consumed:' + binding.source.node_id in lowered.gaps


@pytest.mark.parametrize('mutation', ['event', 'gap', 'child'])
def test_only_empty_identity_can_have_multiple_complement_intervals(real, mutation):
    name, (_, _, _, source, _, _) = real
    if name != 'gqa':
        return  # GEMM's role partition has no split empty complement.
    branch = next(n for n in nodes(source.root) if n.kind == 'branch' and
                  sum(c.kind == 'identity' and not c.domain.empty for _, c in n.children) == 2)
    assert _consumable_branch(branch)
    children = []
    for role, child in branch.children:
        if child.kind == 'identity':
            if mutation == 'event':
                child = replace(child, event_ids=(-1,))
            elif mutation == 'gap':
                child = replace(child, gaps=('uninterpreted metadata',))
            else:
                child = replace(child, children=(('nested', child),))
        children.append((role, child))
    assert not _consumable_branch(replace(branch, children=tuple(children)))
