"""Allocate source totals to a declared representative and repetition plan.

No source parsing, protocol solving, resource-geometry changes or default-route
selection happens here. All quantities retain their original metadata.
"""
from dataclasses import dataclass, replace
from math import isclose, isfinite


@dataclass(frozen=True)
class AverageAllocation:
    component_id: str
    source_work_ref: str
    owner_ref: str
    population_count: int
    execution_count: int | None
    representative_invocations: int | None
    source_totals: tuple
    mean_task_quantities: tuple
    invocation_quantities: tuple
    reconstructed_totals: tuple
    issues: tuple = ()

    @property
    def status(self):
        return 'partial' if self.issues else 'complete'


def allocate_average(component, totals, repetition, representative_invocations):
    owners = {o.owner_id:o for o in repetition.owners}
    if component.owner_ref not in owners:
        raise ValueError('component owner absent from repetition plan')
    owner = owners[component.owner_ref]
    t, d, r = owner.population_count, owner.execution_count, representative_invocations
    if r is not None and (type(r) is not int or r < 0):
        raise ValueError('representative invocation count must be a nonnegative integer')
    issues = list(dict.fromkeys([*repetition.issues, *owner.issues]))
    if r is None: issues.append('representative_invocations_unresolved')
    if d is None: issues.append('task_repetition_mapping_pending')
    if d is not None and d != t: issues.append('task_repetition_count_mismatch')
    means, invocations, reconstructed = [], [], []
    for q in totals:
        value = q.value
        known = value is not None and isfinite(value) and value >= 0
        if not known:
            issues.append('source_quantity_unresolved' if value is None else 'source_quantity_invalid')
        mean = value/t if known and t else 0. if known and value == 0 else None
        denominator = d*r if d is not None and r is not None else None
        amount = value/denominator if known and denominator else 0. if known and value == 0 and denominator == 0 else None
        if known and value > 0 and denominator == 0:
            issues.append('positive_work_without_representative_invocation')
        # Do not publish an apparently usable cost after a structural mismatch.
        if repetition.issues or owner.issues or d is not None and d != t:
            amount = None
        total = amount*denominator if amount is not None and denominator is not None else None
        if known and total is not None and not isclose(value, total, rel_tol=1e-10, abs_tol=1e-10):
            issues.append('representative_work_not_conserved')
        means.append(replace(q, value=mean))
        invocations.append(replace(q, value=amount))
        reconstructed.append(replace(q, value=total))
    return AverageAllocation(component.component_id, component.source_work_ref, component.owner_ref,
        t, d, r, tuple(totals), tuple(means), tuple(invocations), tuple(reconstructed),
        tuple(dict.fromkeys(issues)))
