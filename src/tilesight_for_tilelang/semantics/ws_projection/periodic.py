"""Translate resolved WS event products to bounded periodic operation tables.

No source IR traversal or protocol inference occurs here. Source structure is
used only for placement; all event relations come from the P2 product.
"""
from collections import defaultdict
from dataclasses import dataclass, replace
from math import isclose

from ..model_facts import Operation, Pipeline, Dependency
from .templates import domain_coverage, integer
from .work import union_terms, measure


@dataclass(frozen=True)
class PeriodicProduct:
    pipeline: object = None
    prologue: object = None
    epilogue: object = None
    operations: tuple = ()
    trip_count: int | None = None
    coordinate_ref: str | None = None
    requirements: tuple = ()
    mapping: tuple = ()
    relation_audit: tuple = ()
    control_projection: tuple = ()
    region_partition: object = None
    serial_projection: tuple = ()


def signature(op):
    """Same source family additionally agrees on actor, work, types and storage."""
    return (op.actor, op.family, op.name, op.dtype,
        tuple((q.metric,q.unit,q.basis,q.storage,q.buffer) for q in op.quantities), op.attributes,
        tuple((a.buffer, a.storage, a.mode, a.dtype, a.shape, a.extents,
               a.element_bytes) for a in op.accesses))


def bind_event_operations(plan, work, workload, execution):
    from ..operand_projection import project_operands
    from ..scheduling_plan.instance_inputs import InstanceInput, common_bindings
    from ..workload.ws_ledger.domains import bound_environment
    from ..value_binding import number
    events = {e.event_id:e for e in plan.events}
    sources = {s.source_id:s for s in workload.operations}
    common = common_bindings(execution)
    inputs, attrs = [], {}
    active = [w for w in work.events if w.domain_status == 'resolved' and
              w.ownership == 'local' and any(d.count for d in w.coordinates)]
    for w in active:
        event = events[w.event_ref]
        env = bound_environment(event.operation, common)
        inputs.append(InstanceInput(w.event_ref, w.source_work_ref,
            tuple(env.items()), (1, 1), event.participants))
        attrs[w.event_ref] = tuple((k, str(number(v,env)) if k in ('m','n','k') else str(v))
            for k,v in sources[w.source_work_ref].fact.attributes)
    operands = {o.instance_id:o for o in project_operands(execution,inputs)}
    result = {}
    for w in active:
        event, operand = events[w.event_ref], operands[w.event_ref]
        source = sources[w.source_work_ref]
        p = event.participants
        actor = str((p.frame,p.box.bounds))
        result[w.event_ref] = Operation(w.event_ref,w.source_work_ref,actor,
            source.fact.family,source.fact.name,operand.dtype,w.invocation_quantities,
            operand.accesses,w.multiplicity or (1,1),attrs[w.event_ref] + (
                ('compute_dtype',operand.compute_dtype),('input_dtype',operand.input_dtype)),
            issues=w.issues)
    return result


def event_placements(plan):
    """Place role-local once sites relative to the already identified role loop."""
    nodes, loops = {}, defaultdict(list)
    def visit(node):
        index = len(nodes)
        nodes[node.node_id] = index
        if node.kind == 'role_loop':
            loops[node.loop_ref].append(index)
        for _, child in node.children:
            visit(child)
    visit(plan.prepared.root)
    role_loops = defaultdict(list)
    for r in plan.rounds:
        role_loops[r.role_ref].extend(loops[r.loop_ref])
    all_loops = [n for values in role_loops.values() for n in values]
    result = {}
    for event in plan.events:
        candidates = role_loops.get(event.role_ref)
        if candidates is None:
            # Shared source statements have already been split into participant
            # cells. Use that cell's role, not the first loop of another role.
            cell = getattr(event,'participants',None)
            matching = set()
            if cell is not None:
                for peer in plan.events:
                    other = getattr(peer,'participants',None)
                    if peer.role_ref not in role_loops or other is None or cell.frame!=other.frame:
                        continue
                    if all(max(a,c)<min(b,d) for (a,b),(c,d) in zip(cell.box.bounds,other.box.bounds)):
                        matching.add(peer.role_ref)
            candidates = [i for role in sorted(matching) for i in role_loops[role]] or all_loops
        index = nodes.get(event.source.node_ref)
        if index is None or not candidates:
            result[event.event_id] = None
        else:
            result[event.event_id] = 'pre' if index < min(candidates) else 'post'
    return result


def exact_interval(domains, first, count):
    if any(s.count and (s.first < first or s.last >= first+count) for s in domains):
        return False
    return measure(union_terms(domains)) == count


def project_periodic(plan, candidate, projected, work, workload, execution):
    issues, audit = [], []
    if work.status != 'complete':
        return PeriodicProduct(requirements=(('source_work_binding_incomplete',),))
    bounds = {(integer(r.minimum),integer(r.extent)) for r in plan.rounds if r.activation != 'inactive'}
    if not bounds or any(type(x) is not int for b in bounds for x in b):
        return PeriodicProduct(requirements=(('role_window_alignment_pending',),))
    minimum = max(b[0] for b in bounds)
    count = min(a+b for a,b in bounds)-minimum
    if count <= 0:
        return PeriodicProduct(requirements=(('empty_periodic_scope',),))
    event_ops = bind_event_operations(plan,work,workload,execution)
    coordinate_ref = 'ws-loop:' + plan.scope_id
    axes = {r.source_variable for r in plan.rounds}
    aliases = {'loop:'+axis.source.node_id for event in plan.events
        for axis in event.operation.context.context.axes if axis.variable in axes}
    event_ops = {i:replace(op,accesses=tuple(replace(a,projection=None if a.projection is None else
        tuple(coordinate_ref if ref in aliases else ref for ref in a.projection)) for a in op.accesses))
        for i,op in event_ops.items()}
    from .dispatch import selector_events, eliminate_controls
    controls = selector_events(plan,event_ops)
    projected,control_audit = eliminate_controls(projected,controls)
    control_projection = tuple((event_ops[e],a) for e,a in zip(controls,control_audit))
    event_ops = {i:o for i,o in event_ops.items() if i not in set(controls)}
    placements = event_placements(plan)
    mapping, parts, operations = {}, {}, {}
    event_work = {w.event_ref:w for w in work.events}
    external = {w.event_ref for w in work.events if w.ownership != 'local'}
    families, flips, partition_report = candidate.families, plan.flips, None
    if len(bounds)!=1:
        from .regions import partition_regions,bind_boundary_operands
        partition = partition_regions(plan,candidate,projected,event_ops,event_work,placements,minimum,count)
        partition_report = dict(minimum=minimum,count=count,slices=partition.slices,
            relations=partition.relation_audit,issues=partition.issues,
            entry_relations=tuple(r for r in partition.relations
                if partition.placements.get(r.source)=='pre' and partition.placements.get(r.target)=='body'),
            exit_relations=tuple(r for r in partition.relations
                if partition.placements.get(r.source)=='body' and partition.placements.get(r.target)=='post'),
            initial_satisfactions=getattr(candidate,'initial_satisfactions',()),
            policy='C_only_periodic; preparation_and_drain_sequential; source_coordinates_unchanged')
        if partition.issues:
            return PeriodicProduct(requirements=partition.issues,region_partition=partition_report,
                                   control_projection=control_projection)
        event_ops,event_work = bind_boundary_operands(plan,partition,execution),partition.work
        families,flips,projected = partition.families,partition.flips,partition.relations
        placements = partition.placements
    def add(members, part, operation):
        identity = plan.scope_id + ':periodic:' + str(len(operations))
        operations[identity] = replace(operation,instance_id=identity)
        parts[identity] = part
        for member in members:
            mapping[member] = identity
        return identity
    for f in families:
        members = [m for m in f.members if m.event_ref in event_ops]
        if not members:
            continue
        if f.loop_ref is None:
            for m in members:
                part = placements.get(m.event_ref)
                if part is None:
                    issues.append((m.event_ref,'one_time_placement_missing')); continue
                add((m.event_ref,),part,event_ops[m.event_ref])
            continue
        if f.dense_domain and all(signature(event_ops[m.event_ref]) == signature(event_ops[members[0].event_ref]) for m in members):
            prototype = event_ops[members[0].event_ref]
            quantities = tuple(replace(q,value=sum(event_work[m.event_ref].total_quantities[n].value
                for m in members)/count) for n,q in enumerate(prototype.quantities))
            add(tuple(m.event_ref for m in members),'body',replace(prototype,quantities=quantities))
        else:
            for m in members:
                if not domain_coverage(m.coordinates,minimum,count)[0]:
                    issues.append((m.event_ref,'slot_operation_equivalence_pending')); continue
                add((m.event_ref,),'body',event_ops[m.event_ref])
    # External event endpoints reference already completed preceding work.
    flip_groups = defaultdict(list)
    for flip in flips:
        touching = [r for r in projected if r.kind != 'empty' and flip.event_id in (r.source,r.target)]
        if not touching:
            continue
        neighbors, domains = [], []
        for r in touching:
            outgoing = r.source == flip.event_id
            peer = r.target if outgoing else r.source
            if peer not in mapping:
                issues.append((flip.event_id,'flip_peer_mapping_missing')); continue
            # A drain user does not make one physical slot a different recurring
            # barrier. Region boundaries are consumed by Sequence, below.
            if partition_report is None or placements[flip.event_id]==parts[mapping[peer]]:
                neighbors.append((outgoing,mapping[peer],r.source_event,r.target_event,r.distance))
            domains.append(r.source_domain if outgoing else r.target_domain)
        if any(d is None for d in domains):
            issues.append((flip.event_id,'flip_coordinate_missing')); continue
        is_once = all(d.kind == 'one_time' for d in domains)
        part = placements[flip.event_id] if partition_report is not None else (parts[mapping[next(r.target if r.source==flip.event_id else r.source for r in touching)]]
                if is_once and all((r.target if r.source==flip.event_id else r.source) in mapping for r in touching) else 'body')
        key = (part,flip.threshold,flip.protocol,tuple(sorted(set(neighbors))))
        flip_groups[key].append((flip,tuple(d.coordinates for d in domains)))
    for (part,_,_,_), records in flip_groups.items():
        domains = [d for _,ds in records for d in ds]
        if part=='body' and not exact_interval(domains,minimum,count):
            issues.append((records[0][0].event_id,'flip_periodic_domain_incomplete')); continue
        ids = tuple(f.event_id for f,_ in records)
        add(ids,part,Operation(ids[0],ids[0],'protocol','synchronization','barrier_flip','int32',
            attributes=(('event_semantics','instantaneous'),),disposition='control_endpoint'))
    groups, boundaries = defaultdict(list), []
    for r in projected:
        if r.kind=='empty': continue
        if r.source in external:
            boundaries.append((r.relation_ref,'external_preceding_work')); continue
        if r.source not in mapping or r.target not in mapping:
            issues.append((r.relation_ref,'relation_operation_mapping_missing')); continue
        a,b = mapping[r.source],mapping[r.target]
        pa,pb = parts[a],parts[b]
        if pa != pb:
            boundaries.append((r.relation_ref,'sequence_boundary',pa,pb)); continue
        if pa=='body':
            if r.distance is None or r.issues:
                issues.append((r.relation_ref,'periodic_relative_distance_missing')); continue
            groups[Dependency(a,r.source_event,b,r.target_event,r.distance)].append(r.source_domain.coordinates)
        else:
            groups[Dependency(a,r.source_event,b,r.target_event,0)].append(None)
    edges = []
    for edge, domains in groups.items():
        if parts[edge.source]=='body':
            start = minimum + max(0,-edge.distance)
            size = max(0,count-abs(edge.distance))
            complete = exact_interval(domains,start,size)
            audit.append((edge,tuple(domains),complete))
            if not complete:
                issues.append((edge.source,edge.target,'finite_relation_domain_not_periodic')); continue
        edges.append(edge)
    # Numeric conservation is checked against source-event ownership, not cost names.
    for identity,op in operations.items():
        originals = [event_work[e] for e,i in mapping.items() if i==identity and e in event_work]
        for n,q in enumerate(op.quantities):
            total = sum(w.total_quantities[n].value for w in originals)
            if q.value is None or not isclose(total,q.value*(count if parts[identity]=='body' else 1),rel_tol=1e-9,abs_tol=1e-9):
                issues.append((identity,'periodic_work_not_conserved'))
    mapped = tuple((e,i,parts[i]) for e,i in mapping.items())
    if issues:
        return PeriodicProduct(requirements=tuple(dict.fromkeys(issues)),mapping=mapped,
            relation_audit=tuple(audit)+tuple(boundaries),control_projection=control_projection,
            region_partition=partition_report)
    from ..workload.ws_ledger.conversions import converting_stores
    all_ops, pipelines,serial_audit = [], {}, []
    for part in ('pre','body','post'):
        rows = tuple(op for i,op in operations.items() if parts[i]==part)
        deps = tuple(e for e in edges if parts[e.source]==part)
        rows,deps,_ = converting_stores(rows,deps)
        serial = part!='body' and partition_report is not None
        if serial and rows:
            from ..serial_regions import serialize_region
            rows,deps,record,pending = serialize_region(rows,deps)
            serial_audit.append((part,record))
            if pending:
                return PeriodicProduct(requirements=pending,mapping=mapped,region_partition=partition_report,
                    relation_audit=tuple(audit)+tuple(boundaries),serial_projection=tuple(serial_audit))
        all_ops.extend(rows)
        pipelines[part] = Pipeline(plan.scope_id+':'+part,tuple(o.instance_id for o in rows),deps,serial=serial) if rows else None
    return PeriodicProduct(pipelines['body'],pipelines['pre'],pipelines['post'],tuple(all_ops),count,
        coordinate_ref,mapping=mapped,relation_audit=tuple(audit)+tuple(boundaries),
        control_projection=control_projection,region_partition=partition_report,serial_projection=tuple(serial_audit))
