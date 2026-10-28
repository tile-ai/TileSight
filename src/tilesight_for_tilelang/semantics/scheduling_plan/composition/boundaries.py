"""Reduce produced effects to atomic loop boundaries without rerunning P2."""
from dataclasses import replace

from ...scoped_context import loop_domain_report
from .contracts import Boundary, Effect


def domain_of(node):
    original = node.original
    domain = original.loop if original is not None else None
    return loop_domain_report(domain) if domain is not None else None


def complete_loop_body(boundary, identity, *, count, domain):
    """P3-only model: all executed body operations complete at loop.done.

    The caller supplies only the body's boundary, before header/parent state is
    merged. This records a modeling assumption, not a source wait instruction.
    Unknown effects and internal diagnostics are not discharged by completion.
    """
    if count == 0:
        return Boundary(), None
    record = dict(rule='p3_loop_completion', loop_id=identity, event='done',
        assumption='all operations in the executed loop body, including asynchronous operations, complete at loop.done',
        condition='body executes' if count is None else 'nonzero body', domain=domain,
        closed_protocols=boundary.pending_protocols)
    return replace(boundary, pending_protocols=()), record


def repeated_boundary(boundary, identity, *, count, domain):
    if count == 0:
        return Boundary()
    stamp = ((identity, str(domain), count),)

    def lift(effect):
        region = effect.region
        # A repeated scalar coordinate is not an exact region union. Retaining
        # storage identity with unknown geometry prevents accidental state kills.
        if count != 1:
            region = replace(region, reasons=(*region.reasons, 'whole_loop_may_footprint'))
        return replace(effect, endpoint=identity, region=region, domain=(*effect.domain, *stamp),
                       definite=effect.definite and count == 1)
    def issue(values):
        return tuple(((identity,), d if count is not None and count > 0 else
                      replace(d, definite=False, full_cta=False)) for _, d in values)
    return Boundary(tuple(lift(e) for e in boundary.incoming_reads),
        tuple(lift(e) for e in boundary.outgoing_writes),
        tuple(lift(e) for e in boundary.outstanding_reads),
        tuple(lift(e) for e in boundary.overwrites) if count == 1 else (),
        issue(boundary.issue_first), issue(boundary.issue_last), boundary.pending_protocols,
        boundary.unknown_effects)


def analyzed_loop_boundary(plan, identity):
    same, closure = plan.same_round, plan.cross_round
    domain = dict(source=domain_of(plan.node), effective=plan.node.effective_domain,
                  resolved=None if closure is None else dict(axis_ref=closure.axis_ref,
                      minimum=closure.minimum, extent=closure.extent, trip_count=closure.trip_count))
    count = closure.trip_count if closure is not None else None
    if count == 0:
        return Boundary(), (), domain, None
    if same is None:
        boundary, completion = complete_loop_body(Boundary(unknown_effects=(identity,)), identity,
                                                   count=count, domain=domain)
        return boundary, ((identity, 'p2_relation_product_unavailable'),), domain, completion
    # For multiple rounds all produced read/write accesses are may boundary
    # effects: a single-round incoming/outgoing frontier is insufficient.
    if count == 1:
        frontier = same.frontier
        def convert(records, mode):
            return tuple(Effect(r.endpoint, r.use.region, mode, r.use.occurs, access_ref=r.use.access_ref)
                         for r in records)
        incoming = convert(frontier.incoming_reads, 'read')
        writes = convert(frontier.outgoing_writes, 'write')
        reads = convert(frontier.outstanding_reads, 'read')
        overwrites = tuple(e for e in writes if e.definite)
    else:
        incoming = tuple(Effect(op.endpoint.endpoint_id, u.region, 'read', False, access_ref=u.access_ref)
                         for op in same.projection.operations if op.active for u in op.reads)
        writes = tuple(Effect(op.endpoint.endpoint_id, u.region, 'write', False, access_ref=u.access_ref)
                       for op in same.projection.operations if op.active for u in op.writes)
        reads, overwrites = incoming, ()
    protocols = tuple((identity, e.endpoint, e.name, e.kind, 'p2_protocol_record')
                      for e in same.protocol_events if e.kind != 'ordinary' or e.pending)
    protocols += tuple((identity, s['endpoint'], s['name'], 'p2_rendezvous_record')
                       for s in same.synchronizations)
    boundary = Boundary(incoming, writes, reads, overwrites, same.issue_first, same.issue_last, protocols,
                        tuple(d[0] for d in same.diagnostics))
    boundary, completion = complete_loop_body(
        repeated_boundary(boundary, identity, count=count, domain=domain), identity, count=count, domain=domain)
    return boundary, (), domain, completion


def inherited_requirements(plan):
    same, closure = plan.same_round, plan.cross_round
    findings = list(same.diagnostics if same else ((plan.scope_id, 'same_round_not_run'),))
    treatments = list(same.treatments if same else ())
    if same:
        treatments.extend(t for op in same.projection.operations for t in op.treatments)
    if closure:
        findings.extend((*closure.diagnostics, *closure.issue.diagnostics, *closure.synchronization.diagnostics))
        if closure.memory is not None:
            findings.extend(closure.memory.findings)
        if closure.iteration_treatment is not None:
            treatments.append(closure.iteration_treatment)
    else:
        findings.append((plan.scope_id, 'cross_round_not_run'))
    findings.extend((i.instance_id, 'p2_instance_deferred') for i in plan.deferred_instances if i.disposition != 'inactive')
    findings.extend((n.node_id, 'p2_region_deferred') for n in plan.deferred_regions)
    relation_assumptions = tuple(e for e in (*(same.relations if same else ()),
                                           *(closure.relations if closure else ())) if e.decisions)
    return dict(scope_id=plan.scope_id, findings=tuple(findings), treatments=tuple(treatments),
                relation_assumptions=relation_assumptions,
                relation_status=plan.relation_status)
