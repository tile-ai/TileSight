"""Close solved async links against the common placement, before S7.

This consumes occurrence maps, not protocol operations. Sequential regions
complete before the next region; enclosing serial iteration order dominates
lexical order. A pipeline's own rounds require an explicit matching edge.
"""


def difference(source, target):
    if isinstance(source, int) and isinstance(target, int):
        return target - source
    if isinstance(source, dict) and isinstance(target, dict):
        if source.get('parameter') and source.get('parameter') == target.get('parameter'):
            return target.get('offset', 0) - source.get('offset', 0)
    return None


def ordered(source, target):
    delta = difference(source, target)
    if delta is not None:
        return (delta > 0) - (delta < 0)
    # Independent ranges are Cartesian occurrence sets, not zipped rounds.
    def bounds(value):
        if isinstance(value, int):
            return value, value
        if isinstance(value, dict) and 'start' in value and 'stop' in value:
            step = value.get('step', 1)
            if step > 0 and value['stop'] > value['start']:
                return value['start'], value['start'] + ((value['stop']-1-value['start'])//step)*step
        return None
    a, b = bounds(source), bounds(target)
    if a is not None and b is not None:
        if a[1] < b[0]:
            return 1
        if a[0] > b[1]:
            return -1
        if a[0] == a[1] == b[0] == b[1]:
            return 0
    return None


def close_async_boundaries(plan):
    locations = {}
    def walk(node, path=(), axes=(), orders=()):
        if node['kind'] == 'region':
            locations[node['region_ref']] = path, axes, orders
            return
        if node['kind'] == 'serial_loop':
            axes += (node['axis']['axis_id'],)
        children = node.get('items', ())
        sequential = node['kind'] != 'branch' or len(children) <= 1
        for i, child in enumerate(children):
            walk(child, path+(i,), axes, orders+(sequential,))
    walk(plan.structure)
    coverage = []
    for index, link in enumerate(plan.async_protocol.get('links', ())):
        source, target = link['source'], link['target']
        a, b = locations.get(source['region']), locations.get(target['region'])
        disposition = None
        if a is not None and b is not None:
            common = [axis for axis in a[1] if axis in b[1]]
            relation = 0
            for axis in common:
                relation = ordered(source['iterations'].get(axis), target['iterations'].get(axis))
                if relation != 0:
                    break
            if relation == 1:
                disposition = 'serial_iteration_completion'
            elif relation == 0 and source['region'] != target['region']:
                for depth, (i, j) in enumerate(zip(a[0], b[0])):
                    if i != j:
                        if i < j and a[2][depth] and b[2][depth]:
                            disposition = 'sequential_region_completion'
                        break
            elif relation == 0:
                region = plan.regions[source['region']]
                axis = region.axis['axis_id'] if region.kind == 'pipeline' else None
                distance = difference(source['iterations'].get(axis), target['iterations'].get(axis)) if axis else 0
                if distance is not None and any(
                    edge.source == source['event'] and edge.target == target['event'] and
                    edge.source_event == link['source_event'] and edge.target_event == link['target_event'] and
                    edge.distance == distance for edge in region.constraints):
                    disposition = 'region_constraint'
        coverage.append(dict(link_index=index, disposition=disposition or 'unresolved'))
        if disposition is None:
            plan.regions[target['region']].requirements.append(dict(
                code='async_link_placement_unresolved', owner=target['event'], link_index=index))
    plan.async_protocol['assembly_coverage'] = tuple(coverage)
