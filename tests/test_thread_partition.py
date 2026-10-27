"""Finite physical-domain partition bounds and preservation obligations."""
from dataclasses import replace
from itertools import product
import pytest
from conftest import needs_tilelang

pytestmark = needs_tilelang


def setup(start=0, extent=256, execution='thread'):
    from tilelang import tvm
    from tilesight_for_tilelang.semantics.contracts import ExecutionAxis, SourceRef
    from tilesight_for_tilelang.semantics.dependencies.recursive import root_domain, enter_axis
    t = tvm.tirx
    tx = t.Var('tx', 'int32')
    d = enter_axis(root_domain(), ExecutionAxis(SourceRef(('thread',)), tx, start, extent, execution, 'threadIdx.x'))
    return t, tx, d


def test_nonzero_parent_bounds_and_complement():
    from tilesight_for_tilelang.semantics.dependencies.domains import partition
    t, tx, d = setup(35, 40)
    results = [partition(d, p) for p in (tx % 8 == 0, t.Not(tx % 8 == 0))]
    sets = []
    for result in results:
        assert result.complete
        points = [i for box in result.domains
                  for i in range(int(box.expression_context.ranges[tx].min),
                      int(box.expression_context.ranges[tx].min) + int(box.expression_context.ranges[tx].extent))]
        assert len(points) == len(set(points))
        sets.append(set(points))
    assert sets == [{40, 48, 56, 64, 72}, set(range(35,75)) - {40,48,56,64,72}]
    assert int(d.expression_context.ranges[tx].min) == 35
    assert int(d.expression_context.ranges[tx].extent) == 40


@pytest.mark.parametrize('limit,extent,reason', [('POINT_LIMIT', 256, 'point'), ('BOX_LIMIT', 256, 'box')])
def test_budget_failure_retains_entire_parent(monkeypatch, limit, extent, reason):
    from tilesight_for_tilelang.semantics.dependencies.domains import partition
    from tilesight_for_tilelang.semantics.dependencies import thread_partition
    _, tx, d = setup(extent=extent)
    monkeypatch.setattr(thread_partition, limit, 2)
    result = partition(d, tx % 32 == 0)
    assert not result.complete and not result.domains and len(result.unresolved) == 1
    assert 'participant_partition_' + reason + '_budget_exceeded' in result.unresolved[0].gaps
    assert int(result.unresolved[0].expression_context.ranges[tx].extent) == extent
    assert not d.gaps and not d.predicates


def test_temporal_axis_is_not_enumerated():
    from tilesight_for_tilelang.semantics.dependencies.domains import partition
    _, k, d = setup(execution='temporal')
    result = partition(d, k % 32 == 0)
    assert not result.complete and not result.domains


def test_unknown_parent_predicate_cannot_become_exact():
    from tilesight_for_tilelang.semantics.dependencies.domains import partition
    t, tx, d = setup()
    flag = t.Var('unknown', 'int32')
    result = partition(replace(d, predicates=(flag > 0,)), tx // 32 == 0)
    assert not result.complete and not result.domains


def test_compaction_preserves_exact_sets_and_is_deterministic():
    from tilesight_for_tilelang.semantics.dependencies.thread_partition import compact
    points = [(x,y) for x,y in product(range(7),range(5)) if x+2*y<8 or x%3==0]
    boxes = compact(points, 2)
    assert boxes == compact(list(reversed(points)), 2)
    expanded = [p for box in boxes for p in product(*(range(a,b) for a,b in box))]
    assert len(expanded) == len(set(expanded))
    assert set(expanded) == set(points)
