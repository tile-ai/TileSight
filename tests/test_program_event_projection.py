"""Ordinary and WS producers share one public event-lowering contract."""
from tilesight_for_tilelang.semantics.scheduling_plan.composition.program_table.contracts import (
    ProgramTable, Region, Pipeline, Operation, Launch, Dependency as D)
from tilesight_for_tilelang.semantics.scheduling_plan.composition.program_table.events import normalize_table_events
from conftest import needs_tilelang


def table(edges, instantaneous=False):
    a = Operation('a','a','producer','synchronization','control','int32')
    b = Operation('b','b','consumer','synchronization','control','int32',
                  attributes=(('event_semantics','instantaneous'),) if instantaneous else ())
    p = Pipeline('p',('a','b'),edges)
    return ProgramTable('ordinary',Region('loop','loop',
        (Region('body','pipeline',pipeline='p'),),trip_count=8),(p,),(a,b))


def test_ordinary_start_targets_are_unchanged():
    from dataclasses import replace
    original = table((D('a','done','b','start',1),))
    original = replace(original, operations=tuple(reversed(original.operations)))
    assert normalize_table_events(original) == original


def test_done_target_preserves_original_loop_distance_and_roundtrip():
    original = table((D('a','done','b','done',3),D('b','done','a','start',2)))
    normalized = normalize_table_events(original)
    assert D('a','done','b:completion','start',3) in normalized.pipelines[0].dependencies
    assert D('b','done','b:completion','start',0) in normalized.pipelines[0].dependencies
    assert D('b:completion','done','a','start',2) in normalized.pipelines[0].dependencies
    assert ProgramTable.from_payload(normalized.payload()) == normalized
    assert normalize_table_events(normalized) == normalized


def test_instantaneous_event_has_no_separate_completion_cost_or_identity():
    normalized = normalize_table_events(table((D('a','done','b','done',1),),True))
    assert len(normalized.operations)==2
    assert normalized.pipelines[0].dependencies==(D('a','done','b','start',1),)


def test_instantaneous_start_and_done_targets_canonicalize_before_v2_closure():
    from dataclasses import replace
    from tilesight_for_tilelang.semantics.scheduling_plan.composition.program_table.normalize import normalize_program
    original = table((D('a','done','b','start',0), D('a','done','b','done',0)), True)
    original = replace(original, launch=Launch('main', (('blockIdx.x', 1),), 32))
    closed = normalize_program(original).table
    assert closed is not None
    assert closed.pipelines[0].dependencies == (D('a','done','b','start',0),)


def test_signed_done_target_survives_normalization_and_serialization():
    from tilesight_for_tilelang.semantics.scheduling_plan.composition.program_table.validation import validate_table
    original = table((D('a','done','b','done',-1), D('b','done','a','start',2)))
    normalized = normalize_table_events(original)
    validate_table(normalized)
    assert D('a','done','b:completion','start',-1) in normalized.pipelines[0].dependencies
    assert ProgramTable.from_payload(normalized.payload()) == normalized


@needs_tilelang
def test_native_signed_edges_reach_periodic_lowering_unchanged():
    from tilesight_for_tilelang.backend import load
    from tilesight_for_tilelang.semantics.program_binding import bind_regions
    from tilesight.modeling.ir import Timing
    from tilesight.modeling.program.lowering import lower_launch
    from tilesight.modeling.lowering import lower_periodic
    sight = load().sight
    original = table((D('a','done','b','start',-1), D('b','done','a','start',2)))
    operations = {i:sight.Sync(i, actor=i, timing=Timing(1e-9)) for i in ('a','b')}
    result = bind_regions(original, sight, operations)
    assert result.status == 'bound'
    launch = sight.Launch(name='main', work_axes=(sight.WorkAxis('block',1),),
                          threads=32, body=result.body, residency=1)
    lowered = lower_launch(launch, 'default', sight.WorkGroup(), sight.Options())
    dag = lower_periodic(lowered.kernel, result.body.loop_id)
    assert sorted(e.iteration_distance for e in dag.dependencies) == [-1, 2]
