"""P1 side product: join prepared numeric facts, without parsing or solving events."""
from collections import defaultdict
from dataclasses import dataclass, replace
from fractions import Fraction
from math import fsum
from .analysis import summarize


@dataclass(frozen=True)
class AverageOperation:
    operation_ref: str
    source_ref: str
    actor_ref: str | None
    owner_ref: str
    phase: str
    owner_tasks: int
    mean_count: tuple | None
    quantities: tuple
    total_quantities: tuple
    assumptions: tuple = ()
    issues: tuple = ()
    quantity_domain: str = 'per_owner_task'


@dataclass(frozen=True)
class AverageWork:
    scope_id: str
    counts: object
    operations: tuple
    enabled: bool
    issues: tuple = ()

    @property
    def status(self):
        return 'partial' if self.issues or any(o.issues for o in self.operations) else 'complete'


def instance_bindings(scope):
    """Prepared identity -> (original identity, owner-task coordinates)."""
    def owner_coordinates(coordinates):
        coordinates = tuple(coordinates)
        if coordinates and all(isinstance(row, tuple) and len(row) == 2 for row in coordinates):
            return tuple(value for _, value in coordinates)
        return coordinates

    view = scope.persistent_normalization
    if view is not None and view.status == 'prepared':
        pairs = [(new,(old,owner_coordinates(coordinates)))
                 for new,old,_,coordinates in view.operation_instances]
    else:
        pairs = [(o.instance_id,(o.instance_id,())) for o in scope.operations]
    if len({a for a,_ in pairs}) != len(pairs):
        raise ValueError('duplicate P1 work identity mapping')
    return dict(pairs)


def instance_sources(scope):
    return {prepared: original for prepared, (original, _) in instance_bindings(scope).items()}


def prepare_average_work(scope, counts, ledger):
    """Use the existing P1 identity map and bound rows; never read a cloned tree."""
    if not (scope.scope_id == counts.scope_id == ledger.scope_id):
        raise ValueError('WS numeric side products belong to different scopes')
    if counts.applicability == 'not_applicable_no_outer_task':
        return AverageWork(scope.scope_id,counts,(),False,ledger.issues)
    mapping = instance_sources(scope)
    if len({r.instance_id for r in ledger.rows}) != len(ledger.rows):
        raise ValueError('duplicate prepared workload instance')
    upstream = list(counts.issues) + list(ledger.issues)
    groups = defaultdict(list)
    for row in ledger.rows:
        original = mapping.get(row.instance_id)
        if original is not None:
            groups[original].append(row)
        elif row.instance_id not in ledger.external_references:
            upstream.append((row.instance_id,'prepared_work_identity_missing'))
    result, completed = [], []
    resolvable = {'workload_structural_condition_unresolved', 'workload_loop_domain_unresolved',
                  'workload_operation_activation_unresolved'}
    for count in counts.operations:
        members = groups[count.operation_ref]
        findings = []
        if any(r.source_id != count.source_ref or r.role_ref != count.actor_ref or
               r.task_axes != count.task_axes for r in members):
            findings.append('prepared_work_identity_mismatch')
            members = []
        by_task = defaultdict(list)
        for r in members:
            by_task[r.task_coordinates].append(r)
        if set(by_task) - {s.coordinates for s in count.samples}:
            findings.append('prepared_work_outside_owner_domain')
        samples = []
        for sample in count.samples:
            facts = by_task[sample.coordinates]
            if facts and all(r.invocation_count is not None and r.represented_count is not None for r in facts):
                invocations = sum(r.invocation_count for r in facts)
                represented = sum((Fraction(*r.represented_count) for r in facts),Fraction())
                ratio = (represented.numerator,represented.denominator)
                if ((sample.invocations is not None and sample.invocations != invocations) or
                    (sample.represented is not None and Fraction(*sample.represented) != represented)):
                    sample = replace(sample,issues=sample.issues+('prepared_work_count_disagrees',))
                elif not findings:
                    sample = replace(sample,invocations=invocations,represented=ratio,
                        issues=tuple(i for i in sample.issues if i not in resolvable),
                        assumptions=sample.assumptions+(('P1_bound_count_fact',tuple(r.instance_id for r in facts)),))
            elif sample.invocations != 0:
                sample = replace(sample,issues=sample.issues+('prepared_work_count_missing',))
            samples.append(sample)
        total, mean, nonuniform = summarize(samples)
        row_issues = tuple(dict.fromkeys((*findings,*(i for i in count.issues if i not in resolvable),
                                         *(i for s in samples for i in s.issues))))
        if row_issues:
            mean = None
        if 'task_count_owner_unresolved' in row_issues:
            total,mean,nonuniform = None,None,None
        updated = replace(count,samples=tuple(samples),total_count=total,mean_count=mean,
                          nonuniform=nonuniform,issues=row_issues)
        completed.append(updated)
        issues = list(row_issues)
        if not members and samples: issues.append('prepared_work_quantities_missing')
        issues.extend(i for r in members for i in r.issues)
        template = members[0].total_quantities if members else ()
        metadata = tuple(replace(q,value=None) for q in template)
        if any(tuple(replace(q,value=None) for q in r.total_quantities) != metadata for r in members):
            issues.append('prepared_work_quantity_schema_mismatch')
        totals = []
        if 'prepared_work_quantity_schema_mismatch' not in issues:
            for index,q in enumerate(template):
                values = [r.total_quantities[index].value for r in members]
                value = None if any(v is None for v in values) else fsum(values)
                if value is None: issues.append('prepared_work_quantity_unresolved')
                totals.append(replace(q,value=value))
        tasks = len(samples)
        if not tasks: issues.append('empty_task_population')
        means = tuple(replace(q,value=q.value/tasks if q.value is not None and tasks and not issues else None)
                      for q in totals)
        assumptions = tuple((s.coordinates,s.assumptions) for s in samples if s.assumptions)
        assumptions += tuple(('bound_work',r.instance_id,r.assumptions) for r in members if r.assumptions)
        if any(r.variable_quantities for r in members): assumptions += ('existing_per_operation_round_average',)
        result.append(AverageOperation(count.operation_ref,count.source_ref,count.actor_ref,count.owner_ref,
            count.phase,tasks,mean,means,tuple(totals),assumptions,tuple(dict.fromkeys(issues))))
    updated_counts = replace(counts,operations=tuple(completed))
    return AverageWork(scope.scope_id,updated_counts,tuple(result),True,tuple(upstream))
