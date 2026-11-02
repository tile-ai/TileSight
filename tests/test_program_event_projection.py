"""Ordinary and WS producers share one public event-lowering contract."""
from tilesight_for_tilelang.semantics.scheduling_plan.composition.program_table.contracts import (
    ProgramTable, Region, Pipeline, Operation, Dependency as D)
from tilesight_for_tilelang.semantics.scheduling_plan.composition.program_table.events import normalize_table_events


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
