"""Recursive scope -> logical work order -> official dispatch and reporting."""
from collections import OrderedDict
from dataclasses import replace
from types import SimpleNamespace

import pytest

from conftest import needs_tilelang, needs_tilesight
from tilesight_for_tilelang.errors import Refusal
from tilesight_for_tilelang.semantics.contracts import CtaSwizzle, SourceRef, CtaTrips, LoopN
from tilesight_for_tilelang.semantics.dispatch import ROW, COLUMN, SWIZZLE_ATTRIBUTE, dispatch_payload
from tilesight_for_tilelang.semantics.dispatch_projection import select_dispatch, project_dispatch

pytestmark = needs_tilelang


def native():
    from tilelang import tvm
    return tvm, tvm.tirx


def attribute(body, mechanism=ROW, width=2, value=None):
    tvm, t = native()
    value = value if value is not None else t.call_intrin(
        'handle', tvm.ir.Op.get('tirx.tvm_tuple'), t.StringImm(mechanism), width)
    return t.AttrStmt(t.IntImm('int32', 0), SWIZZLE_ATTRIBUTE, value, body)


def parse(body, *, grid=(3, 5, 2)):
    from test_recursive_kernel_context import binding
    from test_vocabulary_adapter import nodes
    from tilesight_for_tilelang.semantics.structure import extract_structure
    from tilesight_for_tilelang.semantics.dependencies.recursive import interpret
    tvm, t = native()
    x, y, z, tx = [t.Var(name, 'int32') for name in ('unusual_x', 'unusual_y', 'batch', 'lane')]
    stmt = body(x, y, z, tx)
    stmt = binding(tx, 'threadIdx.x', 32, stmt)
    for var, tag, extent in reversed(list(zip((x, y, z), ('blockIdx.x', 'blockIdx.y', 'blockIdx.z'), grid))):
        stmt = binding(var, tag, extent, stmt)
    tree = interpret(extract_structure(stmt), lambda n, d: (n.source,))
    visited = tuple(nodes(tree))
    axes = {n.introduced_axis.physical_tag: n.introduced_axis for n in visited if n.introduced_axis is not None}
    return visited, axes, select_dispatch(visited, axes)


def test_recursive_body_and_source_survive_launch_mapping():
    _, t = native()
    visited, _, (spec, gaps) = parse(lambda x, y, z, tx: attribute(t.Evaluate(x + 3 * y + 15 * z)))
    assert not gaps and spec.mechanism == ROW and spec.panel_width == 2
    assert len([n for n in visited if n.products]) == 1
    assert not [g for n in visited for g in n.gaps]
    assert next(n for n in visited if n.cta_swizzle).source is spec.source


@pytest.mark.parametrize('variant', ['dead', 'absent'])
def test_disabled_or_inactive_attribute_does_not_create_mapper(variant):
    _, t = native()
    visited, _, (spec, gaps) = parse(lambda *args: t.IfThenElse(t.const(False, 'bool'),
        attribute(t.Evaluate(1)), t.Evaluate(2)) if variant == 'dead' else t.Evaluate(2))
    assert spec is None and not gaps
    assert len([n for n in visited if n.products]) == 1


@pytest.mark.parametrize('variant,reason', [
    ('thread', 'selected_participants'), ('cta', 'selected_participants'),
    ('loop', 'loop_scope'), ('nested', 'multiple_scopes'), ('repeated', 'multiple_scopes'),
    ('outer_binding', 'mixed_coordinate_scope'), ('outer_use', 'mixed_coordinate_scope'),
])
def test_scoped_mapping_is_not_globalized_but_body_remains_interpreted(variant, reason):
    _, t = native()
    def body(x, y, z, tx):
        leaf = t.Evaluate(x + y + z)
        mapped = attribute(leaf)
        if variant == 'thread': return t.IfThenElse(tx < 16, mapped, None)
        if variant == 'cta': return t.IfThenElse(x < 2, mapped, None)
        if variant == 'loop': return t.For(t.Var('k', 'int32'), 0, 2, t.ForKind.SERIAL, mapped)
        if variant == 'nested': return attribute(mapped)
        if variant == 'repeated': return t.SeqStmt([mapped, attribute(leaf)])
        if variant == 'outer_binding':
            alias = t.Var('saved_x', 'int32')
            return t.SeqStmt([t.Bind(alias, x), attribute(t.Evaluate(alias))])
        return t.SeqStmt([mapped, t.Evaluate(y)])
    visited, _, (_, gaps) = parse(body)
    assert any(reason in gap for gap in gaps), gaps
    assert any(n.products for n in visited)


def test_mapping_under_constant_branch_and_external_constant_initialization():
    _, t = native()
    _, _, (spec, gaps) = parse(lambda *args: t.SeqStmt([t.Evaluate(1),
        t.IfThenElse(t.const(True, 'bool'), attribute(t.Evaluate(2)), None)]))
    assert spec is not None and not gaps


@pytest.mark.parametrize('variant,reason', [('tuple', 'tuple_not_interpreted'),
    ('mechanism', 'mechanism_not_interpreted'), ('width', 'panel_not_representable')])
def test_decode_gaps_do_not_erase_known_body(variant, reason):
    _, t = native()
    visited, _, _ = parse(lambda *args: attribute(t.Evaluate(3),
        mechanism='unknown' if variant == 'mechanism' else ROW,
        width=0 if variant == 'width' else 2, value=t.IntImm('int32', 1) if variant == 'tuple' else None))
    assert any(reason in gap for n in visited for gap in n.gaps)
    assert len([n for n in visited if n.products]) == 1


def projection_fixture(*, split=False, device_grid=None, cluster=(1, 1, 1), cluster_launch=False):
    from test_access_facts import fixture
    t, walker = fixture()
    x, y, z = [t.Var(name, 'int32') for name in ('arbitrary_x', 'arbitrary_y', 'arbitrary_z')]
    walker.grid = [(z, 'batch', 2), (x, 'columns', 4), (y, 'rows', 3)]
    walker.grid_tags = {x: 'blockIdx.x', y: 'blockIdx.y', z: 'blockIdx.z'}
    walker.splits = {'columns': ('column_hi', 'column_lo', 2)} if split else {}
    grid = OrderedDict((('column_lo', 2), ('column_hi', 2), ('rows', 3), ('batch', 2))) if split else OrderedDict(columns=4, rows=3, batch=2)
    captured = SimpleNamespace(device=SimpleNamespace(grid=device_grid or (4, 3, 2), cluster=cluster,
                                                     cluster_launch=cluster_launch))
    spec = CtaSwizzle(ROW, 2, SourceRef(('root', 'dispatch')))
    return walker, grid, captured, spec, (x, y, z)


@pytest.mark.parametrize('split', [False, True])
def test_logical_work_coordinates_and_official_reversed_split_axes_agree(split):
    walker, grid, captured, spec, (x, y, z) = projection_fixture(split=split)
    mapping, coords = project_dispatch(spec, captured, walker, grid)
    assert mapping.physical_grid == (4, 3, 2)
    assert mapping.original_axes == (('blockIdx.x', 'columns'), ('blockIdx.y', 'rows'), ('blockIdx.z', 'batch'))
    assert mapping.work_axes == tuple(reversed(grid))
    assert coords[:8] == ((0, 0, 0), (0, 1, 0), (1, 0, 0), (1, 1, 0),
                         (2, 0, 0), (2, 1, 0), (3, 0, 0), (3, 1, 0))
    assert mapping.order == tuple((zz, yy, xx // 2, xx % 2) if split else (zz, yy, xx)
                                  for xx, yy, zz in coords)
    groups, runs = walker.work_units([LoopN('repeat', CtaTrips(x + 10 * y + 100 * z), None)], coordinates=coords)
    counts = {gid: dict(trips)['repeat'] for gid, trips in groups}
    assert [counts[gid] for gid, n in runs for _ in range(n)] == [xx + 10 * yy + 100 * zz for xx, yy, zz in coords]
    payload = dispatch_payload(mapping)
    assert payload['coordinate_count'] == 24 and 'order' not in payload


@pytest.mark.parametrize('device_grid,cluster,reason', [
    ((3, 4, 2), (1, 1, 1), 'grid_mismatch'),
    ((4, 3, 2), None, 'facts_not_captured'),
    ((4, 3, 2), (2, 1, 1), 'cluster_mapping'),
])
def test_final_grid_and_cluster_are_not_inferred_from_work_count(device_grid, cluster, reason):
    walker, grid, captured, spec, _ = projection_fixture(device_grid=device_grid, cluster=cluster)
    with pytest.raises(Refusal, match=reason):
        project_dispatch(spec, captured, walker, grid)


@pytest.mark.parametrize('cluster_launch,reason', [(None, 'facts_not_captured'), (True, 'cluster_mapping')])
def test_explicit_unit_cluster_does_not_select_noncluster_template(cluster_launch, reason):
    walker, grid, captured, spec, _ = projection_fixture(cluster_launch=cluster_launch)
    with pytest.raises(Refusal, match=reason):
        project_dispatch(spec, captured, walker, grid)


@pytest.mark.parametrize('explicit', [False, True])
def test_device_capture_preserves_explicit_unit_cluster_origin(explicit):
    from tilesight_for_tilelang.capture import _device_facts
    tvm, t = native()
    func = t.PrimFunc([], t.Evaluate(0)).with_attr('thread_extent', {'blockIdx.x': 4, 'threadIdx.x': 32})
    if explicit:
        func = func.with_attr('cluster_dims', [1, 1, 1])
    facts = _device_facts(SimpleNamespace(device_mod=tvm.IRModule({'main': func}), kernel_source=''))
    assert facts.cluster == (1, 1, 1)
    assert facts.cluster_launch is explicit


def test_missing_unit_axes_are_kept_as_physical_units_not_normalized_axes():
    walker, _, captured, spec, (x, y, z) = projection_fixture()
    walker.grid = [(x, 'columns', 4)]
    walker.grid_tags = {x: 'blockIdx.x'}
    captured.device.grid = (4, 1, 1)
    mapping, coords = project_dispatch(spec, captured, walker, OrderedDict(columns=4))
    assert mapping.physical_grid == (4, 1, 1)
    assert mapping.work_axes == ('columns',)
    assert mapping.order == coords == ((0,), (1,), (2,), (3,))


def test_nonbijective_split_is_a_projection_gap():
    walker, _, captured, spec, _ = projection_fixture()
    walker.splits = {'columns': ('hi', 'lo', 3)}
    with pytest.raises(Refusal, match='normalized_grid_not_bijective'):
        project_dispatch(spec, captured, walker, OrderedDict(lo=3, hi=1, rows=3, batch=2))


def swizzled_copy():
    import tilelang.language as T
    @T.prim_func
    def kernel(A: T.Tensor((2, 5, 3, 32), 'float32'), B: T.Tensor((2, 5, 3, 32), 'float32')):
        with T.Kernel(3, 5, 2, threads=32) as (x, y, z):
            T.use_swizzle(2)
            temporary = T.alloc_fragment((32,), 'float32')
            T.copy(A[z, y, x, 0:32], temporary)
            T.copy(temporary, B[z, y, x, 0:32])
    return kernel


@needs_tilesight
def test_public_mapper_reaches_cache_and_joint_reports(monkeypatch, tmp_path):
    import csv
    import json
    from tilesight_for_tilelang import api, backend
    from tilesight_for_tilelang.entry import KernelRequest
    from tilesight_for_tilelang.joint import associate, joint
    from tilesight_for_tilelang.report import write_bundle
    backend.load()
    from tilesight.modeling.program import cache_binding
    calls = []
    real = cache_binding.model_cache
    def record(problem):
        calls.append(problem)
        return real(problem)
    monkeypatch.setattr(cache_binding, 'model_cache', record)
    p = api.profile_request(KernelRequest(__file__, 'swizzled_copy'), prim_func=swizzled_copy(), residency_override=1)
    assert p.status == 'complete', p.refusal
    mapping = p.program.cta_dispatch
    launch = p.emitted.program.launches[0]
    assert launch.mapper.kind == 'explicit_order'
    assert tuple(a.name for a in launch.work_axes) == mapping.work_axes
    assert tuple(launch.instance_coordinates()) == mapping.order
    assert calls and any(tuple(problem.traversal.coordinates) == mapping.order for problem in calls)
    assert p.capture.device.cluster == (1, 1, 1)
    assert p.capture.device.cluster_launch is False
    metrics = {kind + '_' + axis: {'value': value, 'status': 'supported'} for kind, dims in (
        ('grid', (3, 5, 2)), ('block', p.capture.device.threads)) for axis, value in zip('xyz', dims)}
    observation = {'launch': {'Kernel Name': p.capture.device.symbol}, 'metrics': metrics}
    assert associate(p, observation) == []
    changed = {'launch': observation['launch'], 'metrics': {**metrics,
        'grid_x': {'value': 5, 'status': 'supported'}, 'grid_y': {'value': 3, 'status': 'supported'}}}
    assert any('physical XYZ' in problem for problem in associate(p, changed))
    # Exercise actual re-analysis, not a no-feedback joint identity copy.
    metrics['sm_frequency_hz'] = {'value': 1.5e9, 'status': 'supported'}
    result = joint(p, observation)
    assert result.observation['association']['status'] == 'matched'
    assert result.observation['adopted']['sm_clock_hz'] == 1.5e9
    assert result.program.cta_dispatch is mapping
    assert result.payload()['program']['cta_dispatch'] == p.payload()['program']['cta_dispatch']
    for mode, profile in (('model', p), ('joint', result)):
        paths = write_bundle(profile, tmp_path / mode)
        payload = json.loads(paths['json'].read_text())
        assert payload['program']['cta_dispatch']['physical_grid'] == [3, 5, 2]
        assert 'rasterization2DRow' in paths['html'].read_text()
        trace = json.loads(paths['perfetto'].read_text())
        assert trace['traceEvents'] and trace['adapter_cta_dispatch'] == payload['program']['cta_dispatch']
        with paths['table:cta_dispatch'].open() as stream:
            table = {row['field']: row['value'] for row in csv.DictReader(stream)}
        assert json.loads(table['physical_grid']) == [3, 5, 2]
