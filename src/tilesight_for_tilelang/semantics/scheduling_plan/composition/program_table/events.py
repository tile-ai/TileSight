"""Preserve done-target constraints in the public start-target-only API."""
from dataclasses import replace
from .contracts import Operation, Dependency
from ....model_facts import ParticipantCountFact


def project_completion_events(operations, edges, flips=()):
    flips = set(flips)
    targets = {e.target for e in edges if e.target_event == 'done'} - flips
    markers = {i:i + ':completion' for i in targets}
    rows, links = list(operations), []
    for op in operations:
        if op.instance_id not in targets:
            continue
        marker = markers[op.instance_id]
        rows.append(Operation(marker, op.source_id, op.actor, 'synchronization',
            'completion_endpoint', 'int32', disposition='control_endpoint',
            attributes=(('completes', op.instance_id),),
            participant_count=ParticipantCountFact('not_applicable', None,
                                                    source='synthetic_completion')))
        links.append(Dependency(op.instance_id, 'done', marker, 'start', 0))
    for e in edges:
        source = markers.get(e.source,e.source) if e.source_event=='done' else e.source
        target = markers.get(e.target,e.target) if e.target_event=='done' else e.target
        # A flip's start and done are one instantaneous event. Other done
        # targets wait at a distinct completion marker, without delaying issue.
        links.append(replace(e, source=source, target=target, target_event='start'))
    # start/done references to an instantaneous event intentionally collapse
    # to one public start target.  Canonicalize that projection here; closed
    # validation still rejects duplicate dependencies supplied in V2 itself.
    return tuple(rows), tuple(dict.fromkeys(links)), tuple(sorted(markers.items()))


def normalize_table_events(table):
    """One public-API event conversion for ordinary and WS pipelines alike."""
    import json
    if not any(e.target_event == 'done' for p in table.pipelines for e in p.dependencies):
        return table
    rows = {o.instance_id:o for o in table.operations}
    projected, pipelines, reports = [], [], []
    for p in table.pipelines:
        if p.serial:
            # Sequence already completes every member before the next one.
            # Its audit edges are not public Pipeline dependencies and need no
            # start-target adapter or extra, unordered completion markers.
            pipelines.append(p)
            continue
        members = tuple(rows[i] for i in p.operations)
        instantaneous = {o.instance_id for o in members
                         if dict(o.attributes).get('event_semantics') == 'instantaneous'}
        operations, edges, markers = project_completion_events(members, p.dependencies, instantaneous)
        projected.extend(operations)
        pipelines.append(replace(p, operations=tuple(o.instance_id for o in operations), dependencies=edges))
        if markers or any(e.target_event == 'done' for e in p.dependencies):
            reports.append((p.pipeline_id, markers, tuple(sorted(instantaneous))))
    return replace(table, operations=table.operations + tuple(o for o in projected if o.instance_id not in rows), pipelines=tuple(pipelines),
        ledger=table.ledger + (('public_event_projection', json.dumps(reports)),) if reports else table.ledger)
