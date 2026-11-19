"""Legal mandatory accesses bound loop counts without solving runtime state."""
import pytest
from conftest import needs_tilelang
from test_frontend_s3 import api, analyze
from tilesight_for_tilelang.frontend.scenarios import select_scenarios
from tilesight_for_tilelang.frontend.query import Query

pytestmark = needs_tilelang


@pytest.mark.parametrize('mode', ['forward', 'backward', 'explicit_stride', 'aliased_stride', 'conditional', 'modulo', 'changing_base', 'nested_empty', 'stride_two'])
def test_capacity_model_requires_mandatory_unit_stride_and_invariant_base(mode):
    _, t = api()
    k, j = t.Var('k', 'int32'), t.Var('j', 'int32')
    count = t.decl_buffer((1,), 'int32', name='count')
    base = t.decl_buffer((1,), 'int32', name='base')
    local = t.decl_buffer((1,), 'int32', name='state', scope='local')
    out = t.decl_buffer((73,), 'int32', name='out',
                       strides=[1] if mode == 'explicit_stride' else [0] if mode == 'aliased_stride' else None)
    offset = local[0] if mode == 'changing_base' else base[0]
    index = offset-k if mode == 'backward' else (offset+k)%73 if mode == 'modulo' else offset+2*k if mode == 'stride_two' else offset+k
    body = t.BufferStore(out, 1, [index])
    if mode == 'conditional':body = t.IfThenElse(k < 4, body, None)
    if mode == 'changing_base':body = t.SeqStmt([t.BufferStore(local, local[0]+1, [0]), body])
    if mode == 'nested_empty':body = t.For(j, 0, 0, t.ForKind.SERIAL, body)
    loop = t.For(k, 0, count[0], t.ForKind.SERIAL, body)
    source = analyze(loop, (count, base, out))
    model = select_scenarios(source)
    node = next(n for n in model.nodes.values() if n.kind == 'loop' and n.attributes.get('axis_id') and
                str(model.symbol_objects[n.attributes['axis_id']]) == 'k')
    approximation = node.attributes.get('extent_model')
    if mode in ('forward', 'backward', 'explicit_stride'):
        assert approximation['upper'] == 73
        assert approximation['certainty'] == 'modeled'
        assert approximation['range_evidence'][0]['premise'] == 'legal_memory_access'
        assert approximation['range_evidence'][0]['stride'] == (-1 if mode == 'backward' else 1)
        # Only the loop model changes. The count's source value stays unknown.
        q = Query(model)
        value = q.resolve(node.expr_refs['extent'], model.contexts[node.entry_context_ref])
        assert value.state == 'unresolved'
        assert all(not n.attributes.get('extent_model') for n in source.nodes.values())
    else:
        assert approximation is None
