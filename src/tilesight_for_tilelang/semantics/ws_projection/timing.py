"""Default WS projection: symbolic products, with explicit backend diagnostics.

There is no fallback to finite loop materialization. An unfinished periodic
template is a pending common P3 input, not an executable Loop(1).
"""
from collections import Counter
from dataclasses import dataclass

from .coordinates import CoordinateMap, project_relation
from .templates import build_candidate, candidate_report
from .relations import normalize_relations
from .work import bind_symbolic_work


@dataclass(frozen=True)
class TimingProjection:
    scope_id: str
    pipeline: object = None
    operations: tuple = ()
    requirements: tuple = ()
    report: object = None
    external_instances: tuple = ()
    origin: str = 'ws_symbolic'
    trip_count: int | None = None
    coordinate_ref: str | None = None


def project_timing(plan, ledger, workload, execution):
    """Consume every WS plan identically; names do not select implementations."""
    from ...progress import fact
    maps = {}
    for group in plan.prepared.handoff_groups:
        for axis in group.loop_refs:
            if axis in maps:
                raise ValueError('overlapping WS handoff coordinate groups')
            maps[axis] = CoordinateMap(axis, group.group_id)
    candidate = build_candidate(plan, maps,
        alignment_basis='source-coordinate inventory within P1 handoff groups; '
                        'operation alignment is not yet a backend template')
    normalized = normalize_relations(plan)
    binding = getattr(plan,'workload_binding',None)
    work = binding.original if binding is not None else bind_symbolic_work(plan, ledger)
    coordinate_maps = {m.axis_ref:m for m in candidate.coordinate_maps}
    projected = tuple(project_relation(f.relation, coordinate_maps,
        relation_ref=f.relation_ref + ':' + str(f.validity_index) + ':fragment:' + str(i))
        for i, f in enumerate(normalized.families))
    # Backend conversion diagnostics are distinct from P1/P2 semantic findings.
    pending = [('backend_periodic_template_not_constructed', (plan.scope_id,))]
    multiple = tuple(f.family_id for f in candidate.families if len(f.members) > 1)
    if multiple:
        pending.append(('operation_variant_mapping_pending', multiple))
    once = tuple(e.event_ref for e in work.events if e.loop_ref is None and
                 e.domain_status == 'resolved' and e.ownership == 'local')
    if once:
        pending.append(('one_time_event_placement_pending', once))
    pending.append(('finite_validity_to_backend_constraints_pending',
                    tuple(r.relation_ref for r in projected if r.kind != 'empty')))
    inherited = []
    inherited.extend((plan.scope_id, 'P1_semantics_pending') for _ in plan.prepared.diagnostics)
    inherited.extend((plan.scope_id, 'P2_semantics_pending') for _ in plan.diagnostics)
    if plan.backend_readiness != 'ready_for_ws_projection':
        inherited.append((plan.scope_id, 'P2_projection_readiness_pending'))
    if candidate.issues:
        inherited.append((plan.scope_id, 'symbolic_coordinate_inventory_pending'))
    if normalized.issues or any(r.issues for r in projected):
        inherited.append((plan.scope_id, 'symbolic_relation_projection_pending'))
    if work.status != 'complete':
        inherited.append((plan.scope_id, 'symbolic_work_allocation_pending'))
    requirements = tuple(dict.fromkeys((*inherited, *((plan.scope_id, code) for code, _ in pending))))
    report = candidate_report(candidate)
    report.update(status='pending', representation='symbolic_ws_event_domains', timing_projection='pending',
        requirements=fact(requirements), backend_diagnostics=fact(pending),
        normalized_relations=fact(normalized), all_projected_relations=fact(projected),
        symbolic_work=fact(work), external_references=fact(ledger.external_references))
    report['workload_binding'] = (None if binding is None else fact(dict(
        average_enabled=binding.average.enabled, average_status=binding.average.status,
        average_issues=binding.average.issues,
        average_operations=binding.average.operations, links=binding.links, issues=binding.issues,
        quantity_domain='per_owner_task', replacement='requires_scheduled_measure',
        semantic_analysis='unchanged')))
    report['summary'].update(work_status=work.status, work_event_records=len(work.events),
        work_ledger_rows=len(work.rows), work_row_issues=dict(Counter(x for r in work.rows for x in r.issues)),
        normalized_relation_families=len(normalized.families), normalization_issues=len(normalized.issues),
        all_relation_kinds=dict(Counter(r.kind for r in projected)),
        coordinate_issues=dict(Counter(x[0] for r in projected for x in r.issues)),
        finite_main_loop_materialized=False, backend_status='not_projected')
    return TimingProjection(plan.scope_id, requirements=requirements, report=report,
                            external_instances=ledger.external_references)
