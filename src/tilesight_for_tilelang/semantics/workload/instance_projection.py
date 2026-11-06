"""Detached P1 facts for workload projection; P2 and P3 never import this."""
from dataclasses import dataclass, replace
import json

from .counting_domains import participant_domain_key


@dataclass(frozen=True)
class InstanceWorkProjection:
    instance_id: str
    current_operation_id: str
    workload_ref: str | None
    work_scope_ref: str
    logical_count: object = None
    logical_count_status: str = 'not_applicable'
    participant_domain: object = None
    activation: str = 'active'
    charging_relation: str = 'owner'
    charge_ref: str | None = None
    lineage_ref: str | None = None
    diagnostics: tuple = ()


def _selected_logical_count(node, bindings):
    from .logical_domains import logical_element_domain
    env = {b.variable: b.actual_value for b in bindings if b.actual_value is not None}
    result = logical_element_domain(node, env)
    return result.count, result.status, result.issues


def _scope(instance, projection):
    participant = participant_domain_key(instance.participants)
    value = (instance.pipeline_id or 'outer', projection.current_domain_ref,
             participant, tuple((b.source_loop, b.occurrence, b.representative_index,
                                 b.actual_value) for b in instance.bindings),
             instance.segment_id)
    return 'work-scope:' + json.dumps(value, separators=(',', ':'), ensure_ascii=True)


def build_instance_work_projection(execution):
    """Build the detached side product from completed P1 without mutating it."""
    projections = {p.current_operation_id: p
                   for p in execution.selected.operation_projections}
    contexts = {operation.operation_id: operation.context
                for operation in execution.operations}
    rows = []
    for instance in execution.instances:
        projection = projections.get(instance.source_operation_id)
        context = contexts.get(instance.source_operation_id)
        diagnostics = list(projection.diagnostics if projection is not None else
                           ('workload_lineage_projection_missing',))
        count, status, count_issues = ((None, 'unresolved', ('workload_context_missing',))
            if context is None else _selected_logical_count(context, instance.bindings))
        diagnostics.extend(count_issues)
        # A selected logical domain can be proved empty even when the enclosing
        # P1 instance remains structurally present.  Keep that identity for
        # lineage/dependencies, but make the detached workload projection the
        # authoritative zero-work fact consumed after P3.
        inactive = (instance.disposition == 'inactive' or
                    getattr(instance.participants, 'empty', False) or
                    status in ('exact', 'inactive') and count == 0)
        if inactive and status != 'not_applicable':
            count, status = 0, 'inactive'
        rows.append(InstanceWorkProjection(instance.instance_id,
            instance.source_operation_id,
            projection.workload_ref if projection is not None else None,
            _scope(instance, projection) if projection is not None else
                'work-scope:unresolved:' + instance.instance_id,
            count, status, instance.participants,
            'inactive' if inactive else 'active',
            projection.charging_relation if projection is not None else 'unresolved',
            projection.charge_ref if projection is not None else None,
            projection.current_operation_id if projection is not None else None,
            tuple(dict.fromkeys(diagnostics))))
    owners = {}
    for row in rows:
        if row.workload_ref is None or row.charging_relation != 'owner' or row.activation == 'inactive':
            continue
        owners.setdefault((row.workload_ref, row.work_scope_ref), []).append(row.instance_id)
    conflicts = {identity for values in owners.values() if len(values) > 1 for identity in values}
    return tuple(replace(row, diagnostics=(*row.diagnostics,
        'workload_charging_owner_ambiguous')) if row.instance_id in conflicts else row for row in rows)
