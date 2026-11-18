"""The handoff can be detached and checked without TileLang or TileSight."""
import json
import pytest
from dataclasses import replace
from types import SimpleNamespace as NS
from test_program_region_binding import product
from tilesight_for_tilelang.semantics.scheduling_plan.composition.program_table import finalize_structure
from tilesight_for_tilelang.semantics.scheduling_plan.composition.program_table.contracts import ProgramTable, Operation, Quantity
from tilesight_for_tilelang.semantics.program_binding import bind_regions


@pytest.mark.parametrize('version', (1, 2))
@pytest.mark.parametrize('kind', ('pipeline', 'serial'))
@pytest.mark.parametrize('child_kind', ('loop', 'pipeline'))
def test_operation_regions_reject_nested_structure(version, kind, child_kind):
    from tilesight_for_tilelang.semantics.scheduling_plan.composition.program_table.contracts import (
        Region, Pipeline, Launch, AnalyzableProgramTable, PrimitiveOperation, SyncSpec)
    from tilesight_for_tilelang.semantics.scheduling_plan.composition.program_table.validation import (
        validate_table, validate_analyzable_table)
    root = Region('root', kind, (Region('illegal', child_kind),), pipeline='p')
    pipelines = (Pipeline('p', ('a',), (), serial=kind == 'serial'),)
    if version == 1:
        table = ProgramTable('test', root, pipelines, ())
        validate = lambda: validate_table(table, require_work=False)
    else:
        table = AnalyzableProgramTable('test', root, pipelines,
            (PrimitiveOperation('a', 'a', 'actor', SyncSpec()),),
            Launch('main', (('blockIdx.x', 1),), 32))
        validate = lambda: validate_analyzable_table(table)
    with pytest.raises(ValueError, match='must be a leaf'):
        validate()


def test_serial_outer_loop_can_contain_periodic_loop_and_serial_boundaries():
    from tilesight_for_tilelang.semantics.scheduling_plan.composition.program_table.contracts import Region, Pipeline
    prefix = Region('prefix', 'serial', pipeline='prefix')
    core = Region('core', 'loop', (Region('body', 'pipeline', pipeline='core'),), trip_count=8)
    suffix = Region('suffix', 'serial', pipeline='suffix')
    root = Region('outer', 'loop', (Region('chain', 'sequence', (prefix, core, suffix)),), trip_count=4)
    table = ProgramTable('test', root, (
        Pipeline('prefix', ('a',), (), serial=True), Pipeline('core', ('b',), ()),
        Pipeline('suffix', ('c',), (), serial=True)), ())
    class Sight:
        Actor = staticmethod(lambda actor, ops, **kw: NS(kind='actor', ops=ops))
        Pipeline = staticmethod(lambda actors, **kw: NS(kind='pipeline', actors=actors))
        Loop = staticmethod(lambda name, count, body: NS(kind='loop', count=count, body=body))
        Sequence = staticmethod(lambda children, **kw: NS(kind='sequence', children=children))
    ops = {i: NS(kind='operation', op_id=i, actor='actor', reads=(), writes=()) for i in ('a', 'b', 'c')}
    emitted = bind_regions(table, Sight, ops).body
    assert emitted.kind == 'loop' and emitted.count == 4
    pre, main, post = emitted.body.children
    assert pre.kind == post.kind == 'sequence'
    assert main.kind == 'loop' and main.count == 8 and main.body.kind == 'pipeline'
    assert all(op.kind == 'operation' for actor in main.body.actors for op in actor.ops)


def test_serialized_table_has_no_upstream_objects_and_preserves_constraints():
    table = finalize_structure(product(outer=True), outer_trip_counts={'loop:outer': 11})
    rows = tuple(Operation(i, 'source:' + i, 'actor', 'scalar', 'add', 'float32',
                          (Quantity('operation_count', 'operations', 32., 'scalar_invocation'),),
                          multiplicity=(16, 1)) for i in ('a', 'b', 'inside'))
    table = replace(table, operations=rows)
    payload = json.loads(json.dumps(table.payload()))
    detached = ProgramTable.from_payload(payload)
    assert detached == table and detached.digest == table.digest
    assert not hasattr(detached, 'layout') and not hasattr(detached, 'analysis')
    assert detached.operations[0].quantities[0].value == 32.
    p = next(p for p in detached.pipelines if p.operations == ('inside',))
    assert p.dependencies[0].distance == 1


def test_projection_consumes_only_detached_structure():
    table = ProgramTable.from_payload(json.loads(json.dumps(finalize_structure(product()).payload())))
    class Sight:
        Actor = staticmethod(lambda actor, ops, **kw: NS(actor=actor, ops=ops, **kw))
        Pipeline = staticmethod(lambda actors, **kw: NS(actors=actors, **kw))
        Loop = staticmethod(lambda name, count, body: NS(name=name, count=count, body=body))
        Sequence = staticmethod(lambda children, **kw: NS(children=children, **kw))
        EventRef = staticmethod(lambda op, kind: NS(op=op, kind=kind))
        Dependency = staticmethod(lambda source, target, **kw: NS(source=source, target=target, **kw))
    ops = {i:NS(op_id='official:'+i, actor='actor', reads=(), writes=()) for i in ('a','b','inside')}
    result = bind_regions(table, Sight, ops)
    assert result.status == 'bound'
    assert [l.count for l in result.body.children] == [1, 3, 1]
    assert result.body.children[1].body.dependencies[0].distance == 1


def test_digest_changes_with_work_or_dependencies():
    table = finalize_structure(product())
    assert replace(table, operations=(Operation('a', 'a', 'actor', 'scalar', 'add', 'float32'),)).digest != table.digest
    p = table.pipelines[-1]
    assert replace(table, pipelines=table.pipelines[:-1] + (replace(p, stages=3),)).digest != table.digest


def test_common_loop_boundaries_execute_once_and_do_not_change_body_count():
    from tilesight_for_tilelang.semantics.model_facts import Pipeline, Dependency
    from tilesight_for_tilelang.semantics.scheduling_plan.composition.program_table.validation import validate_table
    c = product()
    plan, = c.layout.pipeline_output.plans
    pre = Pipeline('init', ('init_a','init_b'), (Dependency('init_a','done','init_b','start',0),))
    post = Pipeline('finish', ('store',), ())
    plan = replace(plan,prologue=pre,epilogue=post)
    output = replace(c.layout.pipeline_output, plans=(plan,))
    c = replace(c,layout=replace(c.layout,pipeline_output=output))
    table = finalize_structure(c)
    validate_table(table,require_work=False)
    nested = table.root.children[1]
    assert nested.kind=='sequence'
    assert [r.trip_count for r in nested.children]==[1,3,1]
    assert len({p.pipeline_id for p in table.pipelines})==5
    assert ProgramTable.from_payload(table.payload())==table
