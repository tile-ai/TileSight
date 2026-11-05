"""Bind single-invocation counting domains before P1 transforms instances."""
from dataclasses import dataclass
from math import prod
from ..contracts import LocalWorkFormula
from ..structure_pass import walk_structure
from ..value_binding import operation_identity


@dataclass(frozen=True)
class SourceWork:
    source_id: str
    fact: object
    scalar_domain: str
    scalar_count: object
    formulas: tuple
    issues: tuple = ()
    ws_ref: str | None = None
    role_ref: str | None = None
    activation: str = 'active'
    logical_participants: object = None


@dataclass(frozen=True)
class BoundWorkload:
    operations: tuple[SourceWork, ...]
    inherited_issues: tuple = ()
    ws_scopes: tuple = ()


def product(*values):
    if any(v is None for v in values):
        return None
    if all(type(v) in (int, float) for v in values):
        return prod(values)
    return LocalWorkFormula('product', values)


def physical_count(participants):
    if participants is not None and participants.exact_membership:
        return prod(hi - lo for lo, hi in participants.box.bounds)
    return None


def bind_source_work(structure, local_work):
    from .expression_costs import normalize_expression_costs
    if getattr(structure, 'operation_sites', ()):
        local_work = normalize_expression_costs(structure, local_work)
    from .ws import ownership, scope_reports
    nodes = tuple(walk_structure(structure.normalized_root))
    by_ref = {n.occurrence: n for n in nodes}
    scopes, owners = ownership(structure)
    if owners:
        from .control_costs import classify_control_costs
        local_work = classify_control_costs(structure, local_work, eligible_source_ids=frozenset(owners))
    result = []
    for work in local_work.operations:
        node = by_ref[work.occurrence]
        context = node.context
        scope, role = owners.get(operation_identity(work), (None, None))
        inactive = work.execution_status == 'inactive' or getattr(context, 'empty', False)
        elements = [a for a in context.axes if a.execution in ('parallel_element', 'serial_element')]
        kind = 'logical_elements' if elements else 'physical_threads'
        scalar = product(*(a.extent.value for a in elements)) if elements else physical_count(context.participants)
        issues = list(work.diagnostics)
        has_scalar = any(q.basis == 'scalar_invocation' for q in work.quantities)
        basis = None
        if has_scalar and elements and context.participants is not None and not context.participants.all_threads and not inactive:
            from .counting_domains import resolve_logical_counting_domain
            resolution = resolve_logical_counting_domain(node, elements, nodes)
            basis = resolution.domain
            if basis is None:
                issues.extend((*resolution.issues, 'logical_elements_with_partial_participants'))
                scalar = None
        if inactive:
            scalar = 0
        elif has_scalar and not elements and scalar is None:
            issues.append('physical_participant_count_unresolved')
        formulas = tuple(product(q.formula, scalar) if q.basis == 'scalar_invocation' else
                         q.formula if q.basis == 'collective_invocation' else
                         product(q.formula, dict(work.attributes).get('collective_group_count'))
                         if q.basis == 'collective_group' else None for q in work.quantities)
        result.append(SourceWork(operation_identity(work), work, kind, scalar, formulas, tuple(issues),
            scope.scope_id if scope else None, role.role_id if role else None,
            'inactive' if inactive else 'active', basis))
    return BoundWorkload(tuple(result), local_work.inherited_issues, scope_reports(scopes, result))


def source_work_report(workload):
    from ...progress import fact
    return {'schema': 'tilesight-source-work-binding/v1',
        'operations': [dict(source_id=w.source_id, family=w.fact.family, name=w.fact.name,
            scalar_domain=w.scalar_domain, scalar_count=fact(w.scalar_count),
            formulas=fact(w.formulas), attributes=fact(w.fact.attributes), issues=list(w.issues),
            ws_ref=w.ws_ref, role_ref=w.role_ref, activation=w.activation) for w in workload.operations],
        'inherited_issues': fact(workload.inherited_issues), 'ws_scopes': fact(workload.ws_scopes)}
