"""One recursive source tree, multi-statement element work and lane ordering."""
from dataclasses import replace

import pytest
from conftest import needs_tilelang, needs_tilesight
from test_access_facts import fixture
from test_vocabulary_adapter import collect, forbid_old_visitor, launch, nodes
from tilesight_for_tilelang.semantics.dependencies.ordinary_input import aggregate_element_work, interpret_ordinary
from tilesight_for_tilelang.semantics.dependencies.element_interchange import interchange_gaps
from tilesight_for_tilelang.semantics.recursive_program import lower_program

pytestmark = needs_tilelang


def source_case(*, dependent=False, start=0, nested=False, binding=False, temporal_inside=False,
                selected_branch=False, serial=False):
    t, walker = fixture()
    bx, tx, i, j, k = [t.Var(s, 'int32') for s in ('bx', 'tx', 'i', 'j', 'k')]
    a, b, c = [t.decl_buffer((start + 16,), 'float32', name=s) for s in ('a', 'b', 'c')]
    index = i * 4 + j if nested else i
    value = t.BufferLoad(a, [index]) + t.FloatImm('float32', 1)
    statements = []
    if binding:
        v = t.Var('v', 'float32')
        statements.append(t.Bind(v, value))
        value = v
    statements += [t.BufferStore(b, value, [index]),
                   t.BufferStore(c, t.BufferLoad(b if dependent else a, [index]) * t.FloatImm('float32', 2), [index])]
    body = t.SeqStmt(statements)
    if selected_branch:
        body = t.IfThenElse(t.IntImm('bool', 1), body,
                            None if selected_branch == 'no_else' else t.Evaluate(0))
    if temporal_inside:
        body = t.For(k, 0, 2, t.ForKind.SERIAL, body)
    if nested:
        body = t.For(j, 0, 4, t.ForKind.PARALLEL, body)
    body = t.For(i, start, 4 if nested else 16, t.ForKind.SERIAL if serial else t.ForKind.PARALLEL, body)
    statement = launch(t, bx, 'blockIdx.x', 1, launch(t, tx, 'threadIdx.x', 32, body))
    forbid_old_visitor(walker)
    # Test the projection's serial-element contract independently of source
    # classification. This does not change the production loop classifier.
    return collect(walker, statement, classify_loop=(
        (lambda n, d: 'serial_element') if serial else None))


def leaves(source):
    return [(n, tuple(a for a in n.domain.axes if a.execution.endswith('_element')))
            for n in nodes(source.root) if n.products]


@pytest.mark.parametrize('dependent', [False, True])
@pytest.mark.parametrize('start,nested', [(0, False), (4, False), (0, True)])
def test_multistore_exact_product_accounting(dependent, start, nested):
    adapter, source = source_case(dependent=dependent, start=start, nested=nested)
    original = tuple(source.originals.values())
    projected = aggregate_element_work(source)
    assert not projected.gaps, projected.gaps
    assert len(projected.products) == len(source.originals)
    assert {p.key for p in projected.products} == set(source.originals)
    assert all(p.original is source.originals[p.key] for p in projected.products)
    lowered = lower_program(source, projected, adapter)
    assert not lowered.gaps, lowered.gaps
    assert set(lowered.product_keys) == set(source.originals)
    assert tuple(source.originals.values()) == original
    ordinary = interpret_ordinary(source)
    assert not ordinary.gaps, ordinary.gaps
    assert ordinary.summary.local_complete, ordinary.summary.gaps
    if dependent:
        edges = [d for cell in ordinary.summary.cells for case in cell.summary.cases
                 for d in case.transfer.dependencies]
        assert any(d.kind == 'RAW' for d in edges)


def test_data_binding_requires_actual_definition_and_operand_projection():
    adapter, source = source_case(binding=True)
    projected = aggregate_element_work(source)
    lowered = lower_program(source, projected, adapter)
    assert not lowered.gaps, lowered.gaps
    binding = next(n for n in nodes(source.root) if n.kind == 'binding')
    produced = adapter.values.captured(binding.binding_output.definition)
    assert produced is not None and binding.products
    assert any(b.binding_event == binding.event_ids[0] and b.product_keys
               and b.basis == 'captured_data_value_use' for b in lowered.bindings)


@pytest.mark.parametrize('serial', [False, True])
@pytest.mark.parametrize('branch', [True, 'no_else'])
def test_selected_branch_and_lane_kind_keep_actual_projection(serial, branch):
    adapter, source = source_case(dependent=True, selected_branch=branch, serial=serial)
    result = aggregate_element_work(source)
    assert not result.gaps, result.gaps
    assert not lower_program(source, result, adapter).gaps
    assert not interpret_ordinary(source).gaps
    if branch is True:
        assert any(n.domain.empty for n in nodes(result.root))


@pytest.mark.parametrize('kind', ['WAR', 'WAW'])
def test_permuted_conflict_between_statements_is_not_lane_local(kind):
    _, source = source_case(dependent=True, serial=True)
    ls = leaves(source)
    shared = next(a for p in ls[0][0].products for a in p.accesses
                  if a.mode == 'write' and not a.storage.synthetic)
    def change(access):
        if access.storage.synthetic or access.storage.storage_id != shared.storage.storage_id:
            return access
        access = replace(access, storage=replace(access.storage, shape=(17,)))
        expr = access.normalized_expressions[0]
        if access.mode == 'write':
            return replace(access, mode='read' if kind == 'WAR' else 'write')
        return replace(access, mode='write', normalized_expressions=(expr+1,))
    assert interchange_gaps(altered_facts(source, change)) == (
        'element_interchange_cross_lane_or_alias_conflict',)


def test_element_around_temporal_does_not_interchange_nesting():
    _, source = source_case(temporal_inside=True)
    projected = aggregate_element_work(source)
    assert any('nested_temporal' in g for g in projected.gaps)
    assert not projected.products
    assert any(n.kind == 'loop' and n.introduced_axis.execution == 'temporal'
               for n in nodes(projected.root))


@pytest.mark.parametrize('other_mode', ['read', 'write'])
@pytest.mark.parametrize('modulo', [False, True])
def test_guarded_arm_injectivity_does_not_erase_cross_lane_hazards(other_mode, modulo):
    _, source = source_case(dependent=True, serial=True)
    ls = leaves(source)
    access = next(a for p in ls[0][0].products for a in p.accesses
                  if a.mode == 'write' and not a.storage.synthetic)
    axis, = ls[0][1]
    i = axis.variable
    pairs = []
    for (node, axes), mode, guard in zip(ls, ('write', other_mode), (i >= 8, i < 8)):
        guarded = replace(access, mode=mode, normalized_expressions=(i % 8 if modulo else i,),
            predicate=str(guard), predicate_expressions=(guard,))
        pairs.append((replace(node, products=(replace(node.products[0], accesses=(guarded,)),)), axes))
    gaps = interchange_gaps(pairs)
    if modulo:
        assert 'element_interchange_cross_lane_or_alias_conflict' in gaps
    else:
        assert not gaps, gaps


def altered_facts(source, change):
    return [(replace(node, products=tuple(replace(p, accesses=tuple(change(a) for a in p.accesses))
                                         for p in node.products)), axes) for node, axes in leaves(source)]


@pytest.mark.parametrize('kind', ['constant_write', 'shifted_read', 'broadcast_read', 'permuted_write', 'alias_view', 'overlapping_view'])
def test_noncommuting_lane_accesses_are_not_whole_tile_sequences(kind):
    from tilelang import tvm
    _, source = source_case(dependent=True)
    t = tvm.tirx
    write = next(a for node, _ in leaves(source) for p in node.products for a in p.accesses
                 if a.mode == 'write' and not a.storage.synthetic and a.storage.storage_id.endswith('b'))
    def change(access):
        if access.storage.synthetic or access.storage.storage_id != write.storage.storage_id:
            return access
        expr = access.normalized_expressions[0]
        if kind == 'constant_write' and access.mode == 'write':
            return replace(access, normalized_expressions=(t.IntImm('int32', 0),))
        if kind in ('shifted_read', 'broadcast_read') and access.mode == 'read':
            return replace(access, normalized_expressions=(expr - 1 if kind == 'shifted_read' else t.IntImm('int32', 0),))
        if kind == 'permuted_write' and access.mode == 'write':
            return replace(access, normalized_expressions=(15 - expr,))
        if kind == 'alias_view' and access.mode == 'read':
            return replace(access, storage=replace(access.storage, element_offset='1'))
        if kind == 'overlapping_view':
            return replace(access, storage=replace(access.storage, strides=('0',)))
        return access
    gaps = interchange_gaps(altered_facts(source, change))
    assert gaps


@pytest.mark.parametrize('fault', ['effect', 'gap', 'duplicate'])
def test_structured_scope_keeps_failed_child_and_diagnostics(fault):
    _, source = source_case()
    leaf = leaves(source)[1][0]
    if fault == 'effect':
        event = source.events[leaf.source][0]
        # Any opaque effect must prevent interchange. No work product is added.
        changed = replace(event, effects=(object(),))
        source = replace(source, events={**source.events, leaf.source: (changed,)})
    else:
        def rewrite(n):
            if n is leaf:
                return (replace(n, gaps=('child_semantics_missing',)) if fault == 'gap' else
                        replace(n, kind='sequence', products=(), event_ids=(),
                                children=(('a', n), ('b', n))))
            return replace(n, children=tuple((r, rewrite(c)) for r, c in n.children))
        source = replace(source, root=rewrite(source.root))
    projected = aggregate_element_work(source)
    assert projected.gaps and not projected.products
    if fault == 'gap':
        assert 'child_semantics_missing' in projected.gaps
    if fault == 'duplicate':
        assert 'aggregate_product_invocation_repeated' in projected.gaps


@needs_tilesight
@pytest.mark.parametrize('dependent', [False, True])
def test_public_multistore_program_and_actual_analyze_work(dependent):
    import tilelang.language as T
    from tilesight_for_tilelang.api import profile_primfunc

    @T.prim_func
    def kernel(A: T.Tensor((16,), 'float32'), B: T.Tensor((16,), 'float32'), C: T.Tensor((16,), 'float32')):
        with T.Kernel(1, threads=32):
            for i in T.Parallel(16):
                B[i] = A[i] + 1.0
                C[i] = (B[i] if dependent else A[i]) * 2.0

    profile = profile_primfunc(kernel, residency_override=1)
    assert profile.status == 'complete', profile.refusal
    assert profile.estimate.kernel_body_s > 0
    assert not profile.emitted.operand_bindings.gaps
    ops = profile.payload()['ops']
    assert sum(op['useful_flops'] for op in ops) == 32
    assert len(profile.program.items) == 6  # two source stores: load, compute, store each
    assert not any(getattr(item, 'trips', None) is not None for item in profile.program.items)
    assert not profile.emitted.protocol.relations  # no synthetic barrier was added
    if dependent:
        cross_store = [c for c in profile.emitted.ordinary.consumed
                       if c.kind == 'RAW' and c.rule == 'sequence_completion'
                       and c.source_key[0] != c.target_key[0]
                       and c.relation.source.region.access.storage.storage_id
                       == profile.program.tensors['B'].origin.storage_id]
        assert cross_store
        assert all(c.source_position < c.target_position for c in cross_store)
