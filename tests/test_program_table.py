"""The handoff can be detached and checked without TileLang or TileSight."""
import json
from dataclasses import replace
from types import SimpleNamespace as NS
from test_program_region_binding import product
from tilesight_for_tilelang.semantics.scheduling_plan.composition.program_table import finalize_structure
from tilesight_for_tilelang.semantics.scheduling_plan.composition.program_table.contracts import ProgramTable, Operation, Quantity
from tilesight_for_tilelang.semantics.program_binding import bind_regions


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
