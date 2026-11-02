"""Explicit validation reference; never selected by the staged timing route.

No dependency inference occurs here. The finite graph is an executable reference,
not a compact steady-state template.
"""
from collections import defaultdict
from dataclasses import dataclass, replace
from fractions import Fraction
from math import isclose

from ..model_facts import Operation
from ..scheduling_plan.composition.program_table.contracts import Pipeline, Dependency
from .finite import build_finite_mapping
from .reporting import mapping_report


@dataclass(frozen=True)
class TimingProjection:
    scope_id: str
    pipeline: object
    operations: tuple = ()
    requirements: tuple = ()
    report: object = None
    external_instances: tuple = ()
    origin: str = 'finite_reference'
    trip_count: int | None = 1
    coordinate_ref: str | None = None


def allocate_quantities(row, occurrences, events):
    """Conserve each ledger row; never infer a collective split from thread count."""
    by_round = defaultdict(list)
    for instance in occurrences:
        by_round[instance.coordinate].append(instance)
    allocations, issues = {}, []
    if not by_round:
        if any(q.value is None for q in row.total_quantities):
            return allocations, ('unknown_work_without_event',)
        return allocations, (() if not any(q.value for q in row.total_quantities) else ('positive_work_without_event',))
    for coordinate, members in by_round.items():
        if not row.total_quantities:
            weights = [Fraction(0)] * len(members)
        elif all(events[i.event_ref].partition_kind == 'per_thread' and
                 events[i.event_ref].participation_fraction is not None for i in members):
            weights = [Fraction(*events[i.event_ref].participation_fraction) for i in members]
            if sum(weights) != 1:
                issues.append('thread_work_partition_not_conservative'); continue
        elif len(members) == 1 and events[members[0].event_ref].partition_kind != 'per_thread':
            weights = [Fraction(1)]
        else:
            issues.append('collective_work_partition_unresolved'); continue
        for instance, weight in zip(members, weights):
            allocations[instance.instance_id] = tuple(replace(q,
                value=None if q.value is None else q.value / len(by_round) * float(weight))
                for q in row.total_quantities)
    if not issues:
        for n, q in enumerate(row.total_quantities):
            if q.value is None or not isclose(sum(v[n].value for v in allocations.values()), q.value,
                                              rel_tol=1e-10, abs_tol=1e-10):
                issues.append('allocated_work_not_conserved')
    return allocations, tuple(dict.fromkeys(issues))


def project_timing(plan, ledger, workload, execution):
    from ..operand_projection import project_operands
    from ..scheduling_plan.instance_inputs import InstanceInput, common_bindings
    from ..workload.ws_ledger.domains import bound_environment
    from ..value_binding import number

    mapping = build_finite_mapping(plan)
    report = mapping_report(mapping)
    report['representation'] = 'finite_dependency_reference_Loop_1'
    report['timing_projection'] = 'allocated'
    requirements = []
    if mapping.status != 'complete':
        requirements.append((plan.scope_id, 'ws_dependency_mapping_incomplete'))
    if ledger.status != 'complete':
        requirements.append((plan.scope_id, 'ws_workload_incomplete'))
    events = {e.event_id: e for e in plan.events}
    rounds = {r.loop_ref: r for r in plan.rounds}
    sources = {s.source_id: s for s in workload.operations}
    rows = {r.instance_id: r for r in ledger.rows}
    grouped = defaultdict(list)
    for instance in mapping.instances:
        if instance.kind == 'thread_event' and instance.work_ownership == 'local':
            grouped[instance.endpoint_ref].append(instance)
    quantities, audits = {}, []
    for endpoint, instances in grouped.items():
        row = rows.get(endpoint)
        if row is None:
            requirements.append((endpoint, 'ws_workload_row_missing')); continue
        values, issues = allocate_quantities(row, instances, events)
        quantities.update(values)
        requirements.extend((endpoint, reason) for reason in issues + row.issues)
        audits.append(dict(endpoint=endpoint, instances=len(instances),
            source_totals=row.total_quantities, issues=issues,
            approximation='per_operation_round_average' if row.variable_quantities else None))
    for endpoint, row in rows.items():
        if endpoint not in grouped and any(q.value for q in row.total_quantities):
            requirements.append((endpoint, 'positive_work_without_event'))

    common, inputs, attributes = common_bindings(execution), [], {}
    for instance in mapping.instances:
        if instance.kind != 'thread_event' or instance.work_ownership != 'local':
            continue
        event = events[instance.event_ref]
        env = bound_environment(event.operation, common)
        if instance.axis_ref:
            env[rounds[instance.axis_ref].source_variable] = instance.coordinate
        inputs.append(InstanceInput(instance.instance_id, instance.source_work_ref,
                                    tuple(env.items()), (1, 1), event.participants))
        source = sources.get(instance.source_work_ref)
        attrs = []
        for k, v in source.fact.attributes if source else ():
            value = number(v, env) if k in ('m', 'n', 'k') else v
            attrs.append((k, str(value)))
        attributes[instance.instance_id] = tuple(attrs)
    operands = {o.instance_id:o for o in project_operands(execution, inputs)}
    operations, external = [], []
    for instance in mapping.instances:
        identity = plan.scope_id + ':' + instance.instance_id
        if instance.kind != 'thread_event' or instance.work_ownership != 'local':
            operations.append(Operation(identity, instance.source_work_ref or instance.event_ref,
                instance.event_ref, 'synchronization', 'ws_boundary', 'int32', disposition='control_endpoint',
                attributes=(('event_semantics','instantaneous'),) if instance.kind=='barrier_flip' else ()))
            if instance.work_ownership == 'external_reference':
                external.append(instance.endpoint_ref)
            continue
        event = events[instance.event_ref]
        source = sources.get(instance.source_work_ref)
        operand = operands[instance.instance_id]
        row = rows.get(instance.endpoint_ref)
        operations.append(Operation(identity, instance.source_work_ref, instance.event_ref,
            source.fact.family if source else 'unknown', source.fact.name if source else '', operand.dtype,
            quantities.get(instance.instance_id, ()), operand.accesses,
            row.multiplicity if row and row.multiplicity else (1, 1),
            attributes[instance.instance_id] + (('compute_dtype', operand.compute_dtype),('input_dtype',operand.input_dtype)),
            issues=(() if instance.instance_id in quantities else ('ws_allocation_missing',))))
    from .value_reuse import reuse_dependencies
    reuse_edges, reuse_issues = reuse_dependencies(mapping, events, sources)
    requirements.extend(reuse_issues)
    edges = tuple(Dependency(plan.scope_id + ':' + e.source, e.source_event,
            plan.scope_id + ':' + e.target, e.target_event, 0) for e in mapping.edges) + reuse_edges
    from ..workload.ws_ledger.conversions import converting_stores
    operations, edges, conversions = converting_stores(operations, edges)
    pipeline = Pipeline(plan.scope_id + ':finite', tuple(o.instance_id for o in operations),
                        tuple(dict.fromkeys(edges)))
    from ...progress import fact
    report['workload_allocation'] = fact(audits)
    report['requirements'] = requirements
    report['value_reuse_links'] = fact(reuse_edges)
    report['cost_decomposition'] = conversions
    report['completion_endpoints'] = 'projected_by_common_program_table_event_lowering'
    report['timing_projection'] = 'pending' if requirements else 'allocated'
    report['assumptions'] = (*report.get('assumptions', ()),
        'finite_dependency_projection; fixed_residency; not_compact_periodic_template')
    return TimingProjection(plan.scope_id, pipeline, tuple(operations), tuple(requirements), report,
                            tuple(dict.fromkeys(external)))
