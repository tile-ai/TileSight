from types import SimpleNamespace
from copy import deepcopy
import pytest
from tilesight_for_tilelang.frontend.contracts import Fact
from tilesight_for_tilelang.frontend.dependency.contracts import Region, Constraint
from tilesight_for_tilelang.frontend.assembly.structure import translate


def axis(name, count):
    return dict(axis_id=name, lower=Fact.known(0), extent=Fact.known(count), step=1)


def test_opaque_region_retains_signed_event_edges_and_outer_loop():
    region = Region('core', 'pipeline', 'source', 'anything', axis('k', 128),
        events={'a': object(), 'b': object()}, constraints=(
            Constraint('a', 'start', 'b', 'start', -1, ('proved',)),))
    placement = dict(kind='serial_loop', source_node_ref='outer', axis=axis('j', 4),
                     items=[dict(kind='region', region_ref='core')])
    result = translate(placement, {'core': region})
    assert not result.requirements
    assert result.root.trip_count == 4
    assert result.root.children[0].children[0].trip_count == 128
    assert result.pipelines[0].dependencies[0].distance == -1
    assert [a['axis_id'] for a in result.enclosing_axes['a']] == ['j', 'k']
    assert region.origin == 'anything'  # No origin-based branch in the adapter.


def test_thread_branch_is_not_silently_serialized_and_zero_loop_is_empty():
    branch = dict(kind='branch', source_node_ref='split', items=[{}, {}])
    assert translate(branch, {}).requirements == (('split', 'assembly_placement_unresolved'),)
    empty = dict(kind='serial_loop', source_node_ref='zero', axis=axis('k', 0), items=[branch])
    result = translate(empty, {})
    assert result.root.kind == 'sequence' and not result.root.children and not result.requirements


def test_repeated_placement_cannot_duplicate_cost_ownership():
    r = Region('r', 'segment', 'source', 'test', events={'a': object()})
    node = dict(kind='region', region_ref='r')
    with pytest.raises(ValueError, match='multiple regions'):
        translate(dict(kind='sequence', items=[node, node]), {'r': r})


def test_explicit_sequence_does_not_reenter_periodic_scheduling():
    r = Region('r', 'segment', 'source', 'any_origin', events={'a': object(), 'b': object()},
        constraints=(Constraint('a','done','b','start',0,('finite_serial_boundary',)),),
        execution_mode='sequence')
    result = translate(dict(kind='region', region_ref='r'), {'r':r})
    assert not result.requirements
    assert result.pipelines[0].serial
    assert result.root.children[0].kind == 'serial'
    # A one-round ordinary dependency graph still permits overlap. S7 does
    # not infer sequential execution from a trip count or provenance string.
    r.execution_mode = 'dependency_graph'
    result = translate(dict(kind='region', region_ref='r'), {'r':r})
    assert not result.pipelines[0].serial
    assert result.root.children[0].kind == 'pipeline'


def test_region_reference_cannot_silently_drop_nested_placement():
    r = Region('r', 'segment', 'source', 'test', events={'a': object()})
    with pytest.raises(ValueError, match='placement must be a leaf'):
        translate(dict(kind='region', region_ref='r', items=[
            dict(kind='serial_loop', axis=axis('k', 8), items=[])]), {'r': r})
