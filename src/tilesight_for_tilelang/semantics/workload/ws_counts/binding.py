"""Apply an already-bound fixed unit workload; never interpret IR or protocols."""
from dataclasses import dataclass, replace
from fractions import Fraction


@dataclass(frozen=True)
class MeanWork:
    operation_ref: str
    quantities: tuple
    issues: tuple = ()
    assumptions: tuple = ()


def bind_fixed_work(counts, unweighted_unit_quantities):
    """Caller supplies the fixed-tile workload. Represented counts own cap16 weight."""
    issues = list(counts.issues)
    if counts.mean_count is None:
        issues.append('empty_task_population' if counts.total_count==(0,1) else 'task_mean_count_unresolved')
    if any(q.value is None for q in unweighted_unit_quantities):
        issues.append('fixed_unit_work_unresolved')
    factor = Fraction(*counts.mean_count) if counts.mean_count is not None and not issues else None
    result = tuple(replace(q,value=float(q.value*factor) if q.value is not None and factor is not None else None)
                   for q in unweighted_unit_quantities)
    assumptions = tuple((s.coordinates,s.assumptions) for s in counts.samples if s.assumptions)
    return MeanWork(counts.operation_ref,result,tuple(dict.fromkeys(issues)),assumptions)
