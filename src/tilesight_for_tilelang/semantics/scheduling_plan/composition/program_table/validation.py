"""Internal handoff consistency checks; no source-semantic admission rules."""
from collections import Counter


def validate_table(table, *, require_work=True):
    def unique(values, name):
        if len(values) != len(set(values)):
            raise ValueError('duplicate ' + name)
    unique([p.pipeline_id for p in table.pipelines], 'pipeline ID')
    unique([o.instance_id for o in table.operations], 'operation instance ID')
    pipelines = {p.pipeline_id: p for p in table.pipelines}
    region_ids, referenced = [], []
    def visit(region):
        region_ids.append(region.region_id)
        if region.kind in ('pipeline','serial'):
            if region.pipeline not in pipelines:
                raise ValueError('unknown pipeline reference')
            referenced.append(region.pipeline)
            if pipelines[region.pipeline].serial != (region.kind=='serial'):
                raise ValueError('serial region/table mode mismatch')
        elif region.kind == 'loop':
            if len(region.children) != 1:
                raise ValueError('loop must have one body')
        elif region.kind not in ('sequence', 'deferred'):
            raise ValueError('unknown table region kind')
        for child in region.children:
            visit(child)
    visit(table.root)
    unique(region_ids, 'region ID')
    if Counter(referenced) != Counter({i: 1 for i in pipelines}):
        raise ValueError('pipeline ownership is not one-to-one')
    members = [i for p in table.pipelines for i in p.operations]
    unique(members, 'pipeline operation ownership')
    if require_work and set(members) != {o.instance_id for o in table.operations}:
        raise ValueError('operation table differs from pipeline members')
    for p in table.pipelines:
        ordinal={identity:i for i,identity in enumerate(p.operations)}
        for edge in p.dependencies:
            if edge.source not in p.operations or edge.target not in p.operations:
                raise ValueError('dependency endpoint outside pipeline')
            if edge.source_event not in ('start', 'done') or edge.target_event not in ('start', 'done'):
                raise ValueError('invalid event kind')
            if type(edge.distance) is not int:
                raise ValueError('invalid dependency distance')
            if p.serial and (edge.distance or ordinal[edge.source]>=ordinal[edge.target]):
                raise ValueError('serial operation order violates recorded dependency')
