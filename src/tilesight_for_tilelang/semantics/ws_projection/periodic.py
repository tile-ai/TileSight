"""Translate resolved WS event products to bounded periodic operation tables.

No source IR traversal or protocol inference occurs here. Source structure is
used only for placement; all event relations come from the P2 product.
"""
from collections import defaultdict
from dataclasses import dataclass, replace

from ..model_facts import Operation
from .templates import integer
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
    template_projection: object = None
    work_projection: object = None
    relation_projection: object = None
    assembly_projection: object = None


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


def project_periodic(plan, candidate, projected, work, workload, execution,
                     workload_binding=None):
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
    event_work = {w.event_ref:w for w in work.events}
    event_records = {e.event_id:e for e in plan.events}
    placements = event_placements(plan)
    external = {w.event_ref for w in work.events if w.ownership != 'local'}
    from .finite_boundaries import normalize_finite_boundaries
    finite = normalize_finite_boundaries(projected, plan.flips, placements, minimum, count, external)
    if finite.issues:
        return PeriodicProduct(requirements=finite.issues, relation_audit=finite.audit)
    projected, flips, placements = finite.relations, finite.flips, finite.placements
    from .dispatch import selector_events, eliminate_controls
    controls = selector_events(plan,event_ops)
    projected,control_audit = eliminate_controls(projected,controls)
    control_projection = tuple((event_ops[e],a) for e,a in zip(controls,control_audit))
    # Region partitioning only retains schedulable prefix/body/suffix events.
    # Product B still needs the original work/domain and participant records
    # for dependency-only controls so it can prove that their source budgets
    # were deliberately discarded rather than silently lost.
    control_event_work = {event_ref:event_work[event_ref] for event_ref in controls
                          if event_ref in event_work}
    control_event_records = {event_ref:event_records[event_ref] for event_ref in controls
                             if event_ref in event_records}
    event_ops = {i:o for i,o in event_ops.items() if i not in set(controls)}
    families, partition_report = candidate.families, None
    if len(bounds)!=1:
        from .regions import partition_regions,bind_boundary_operands
        partition = partition_regions(replace(plan, flips=flips),candidate,projected,event_ops,event_work,placements,minimum,count)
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
        event_records = {key:event_records[original]
            for original,key,_,_,_ in partition.slices if original in event_records}
        event_work.update(control_event_work)
        event_records.update(control_event_records)
        families,flips,projected = partition.families,partition.flips,partition.relations
        placements = partition.placements
    from .operation_templates import project_operation_templates
    templates = project_operation_templates(plan.scope_id,families,event_ops,placements,
                                             minimum,count,controls,control_projection)
    from .template_work import bind_template_work
    work_projection = bind_template_work(
        templates,work,event_work,event_records,count,workload_binding)
    from .template_relations import project_template_relations
    relation_projection = project_template_relations(plan.scope_id,plan,projected,flips,templates,
        work_projection,placements,minimum,count,external)
    relation_projection = replace(relation_projection, audit=(*finite.audit, *relation_projection.audit))
    from .assembly import assemble_pipeline_plan
    assembly = assemble_pipeline_plan(plan.scope_id,relation_projection,partition_report)
    requirements = tuple(dict.fromkeys((*templates.requirements,*work_projection.requirements,
                                        *relation_projection.requirements,*assembly.requirements)))
    mapped = tuple((row.event_ref,row.operation_ref,row.region) for row in relation_projection.dispositions
                   if row.operation_ref is not None)
    relation_audit = tuple(relation_projection.audit) + tuple(
        (row.relation_ref,row.disposition,row.source,row.target,row.issues)
        for row in relation_projection.relations)
    return PeriodicProduct(assembly.pipeline if not requirements else None,
        assembly.prologue if not requirements else None,assembly.epilogue if not requirements else None,
        assembly.operations if not requirements else (),count if not requirements else None,
        coordinate_ref if not requirements else None,requirements,mapped,relation_audit,
        control_projection,partition_report,assembly.serial_projection,
        templates,work_projection,relation_projection,assembly)
