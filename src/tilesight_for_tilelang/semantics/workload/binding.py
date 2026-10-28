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


@dataclass(frozen=True)
class BoundWorkload:
    operations: tuple[SourceWork, ...]
    inherited_issues: tuple = ()


def product(*values):
    if any(v is None for v in values):
        return None
    if all(type(v) in (int, float) for v in values):
        return prod(values)
    return LocalWorkFormula('product', values)


def physical_count(participants):
    if participants is not None and participants.definite and participants.box is not None:
        return prod(hi - lo for lo, hi in participants.box.bounds)
    return None


def bind_source_work(structure, local_work):
    from .expression_costs import normalize_expression_costs
    if getattr(structure, 'operation_sites', ()):
        local_work = normalize_expression_costs(structure, local_work)
    contexts = {n.occurrence: n.context for n in walk_structure(structure.normalized_root)}
    result = []
    for work in local_work.operations:
        context = contexts[work.occurrence]
        elements = [a for a in context.axes if a.execution in ('parallel_element', 'serial_element')]
        kind = 'logical_elements' if elements else 'physical_threads'
        scalar = product(*(a.extent.value for a in elements)) if elements else physical_count(context.participants)
        issues = list(work.diagnostics)
        has_scalar = any(q.basis == 'scalar_invocation' for q in work.quantities)
        if has_scalar and elements and context.participants is not None and not context.participants.full_cta:
            issues.append('logical_elements_with_partial_participants')
            scalar = None
        formulas = tuple(product(q.formula, scalar) if q.basis == 'scalar_invocation' else
                         q.formula if q.basis == 'collective_invocation' else None for q in work.quantities)
        result.append(SourceWork(operation_identity(work), work, kind, scalar, formulas, tuple(issues)))
    return BoundWorkload(tuple(result), local_work.inherited_issues)


def source_work_report(workload):
    from ...progress import fact
    return {'schema': 'tilesight-source-work-binding/v1',
        'operations': [dict(source_id=w.source_id, family=w.fact.family, name=w.fact.name,
            scalar_domain=w.scalar_domain, scalar_count=fact(w.scalar_count),
            formulas=fact(w.formulas), attributes=fact(w.fact.attributes), issues=list(w.issues)) for w in workload.operations],
        'inherited_issues': fact(workload.inherited_issues)}
