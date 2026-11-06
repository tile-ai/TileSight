"""Count prepared instances and bind existing source workload formulas."""
from collections import defaultdict
from dataclasses import replace
from fractions import Fraction
from math import fsum
from .contracts import WorkLedger, WorkRow, SourceTotal
from .domains import bound_environment, select_rounds
from .ownership import ownership, owned_tasks
from ..projection import project_quantities
from ..logical_domains import logical_element_domain, separate_predicates, variables
from ...model_facts import Quantity
from ...value_binding import storage
from ...scheduling_plan.instance_inputs import InstanceInput, common_bindings


def rational(value):
    return None if value is None else (value.numerator, value.denominator)


def prototype(source, value=None):
    return tuple(Quantity(q.metric, q.unit, value, q.basis,
                         storage(q.memory_scope) if q.memory_scope else None, q.buffer_ref)
                 for q in source.fact.quantities)


def integrate(source, op, loop, domain, common, limit, logical_audit=None):
    count = domain.count
    if count is None:
        return prototype(source), prototype(source), None, domain.issues
    if not count:
        return prototype(source, 0.), prototype(source, 0.), False, ()
    env = bound_environment(op, common)
    def project(bindings):
        logical = (logical_element_domain(op.context, bindings, predicates=op.predicates)
                   if source.scalar_domain == 'logical_elements' else None)
        if logical is not None and logical.status != 'not_applicable' and logical_audit is not None:
            logical_audit.append((tuple((str(v), n) for v, n in bindings.items()), logical))
        return project_quantities(source, InstanceInput(op.instance_id, source.source_id,
            tuple(bindings.items()), op.cost_weight, op.participants,
            logical_count=logical.count if logical else None,
            logical_count_status=logical.status if logical else 'not_applicable',
            diagnostics=logical.issues if logical else ()))
    base, issues = project(env)
    logical_terms = separate_predicates(op.context.context, op.predicates)[0] if source.scalar_domain == 'logical_elements' else ()
    round_sensitive = loop is not None and (any(loop.header.variable in variables(p) for p,_,_ in logical_terms)
        or any(loop.header.variable in variables(getattr(getattr(a,'extent',None),'value',None))
               or loop.header.variable in variables(getattr(getattr(a,'minimum',None),'value',None))
               for a in op.context.context.axes if a.execution in ('parallel_element','serial_element')))
    if all(q.value is not None for q in base) and not round_sensitive:
        return tuple(replace(q, value=q.value*count) for q in base), base, False, issues
    if not loop:
        return base, base, None, issues
    if count > limit:
        return prototype(source), prototype(source), None, ('workload_quantity_integration_budget',)
    quantities = [[] for _ in base]
    findings = []
    for start, length in domain.spans:
        for coordinate in range(start, start+length):
            row, reasons = project(env | {loop.header.variable: coordinate})
            findings.extend(reasons)
            for bucket, q in zip(quantities, row):
                bucket.append(q.value)
    totals = tuple(replace(q, value=None if any(v is None for v in bucket) else fsum(bucket))
                   for q, bucket in zip(base, quantities))
    averages = tuple(replace(q, value=None if q.value is None else q.value/count) for q in totals)
    variable = None if any(q.value is None for q in totals) else any(len(set(v))>1 for v in quantities)
    return totals, averages, variable, tuple(dict.fromkeys(findings))


def build_ledger(scope, workload, common=(), *, integration_limit=65536):
    """One local workload owner per P1 operation, never per P2 event shard."""
    if integration_limit < 1:
        raise ValueError('integration limit must be positive')
    view = scope.persistent_normalization
    if view is not None and view.status != 'prepared':
        return WorkLedger(scope.scope_id, issues=('persistent_task_view_incomplete',))
    prepared = view.scope if view is not None else scope
    original = {op.instance_id: op for op in scope.operations}
    source_map = {new: old for new, old, _, _ in view.operation_instances} if view else {i:i for i in original}
    declared = {w.source_id:w for w in workload.operations}
    owners = ownership(scope)
    loops = {l.loop_ref:l for l in prepared.loops}
    membership, seen = {}, set()
    def visit(node, stack=(), dead=False):
        dead |= node.activation == 'inactive'
        for identity in node.operations:
            if identity in seen:
                raise ValueError('duplicate prepared workload owner: '+identity)
            seen.add(identity)
            membership[identity] = (stack, dead)
        if node.kind == 'role_loop':
            stack += (node.loop_ref,)
        for _, child in node.children:
            visit(child, stack, dead)
    visit(prepared.root)
    if seen != {o.instance_id for o in prepared.operations}:
        raise ValueError('WS workload inventory differs from prepared tree')
    rows, groups, specs = [], defaultdict(list), {}
    task_cache = {}
    for op in prepared.operations:
        old = original[source_map[op.instance_id]]
        source = declared.get(op.source_operation_id)
        stack, dead = membership[op.instance_id]
        axes, phase = owners[old.instance_id]
        axis_refs = tuple(a.source_ref for a in axes)
        env = bound_environment(op, common)
        coordinates = tuple(env[a.variable] for a in axes) if all(a.variable in env for a in axes) else None
        phase = ('loop_header' if phase=='body' and not stack else phase) or ('body' if stack else 'outside_loop')
        key = (op.source_operation_id, op.role_ref, phase, axis_refs)
        if axis_refs not in task_cache:
            task_cache[axis_refs] = owned_tasks(scope, axes)
        tasks, task_issues = task_cache[axis_refs]
        specs[key] = (source, tasks, task_issues)
        loop = loops[stack[0]] if len(stack)==1 else None
        issues, assumptions, logical_audit = [], [], []
        if len(stack)>1:
            issues.append('workload_nested_retained_loop_pending')
        if coordinates is None and not dead and op.activation != 'inactive':
            issues.append('workload_owned_coordinate_unresolved')
        if source is None:
            issues.append('workload_fact_missing')
        protocol_only = source is not None and not source.fact.quantities and not source.issues
        modeled = replace(op, activation='inactive') if dead or source and source.activation=='inactive' else op
        if protocol_only:
            count, represented, totals, average, variable = None, None, (), (), False
            basis = 'zero_work_reference; protocol_counts_not_evaluated'
        else:
            residual = (separate_predicates(modeled.context.context, modeled.predicates)[1]
                        if source and source.scalar_domain == 'logical_elements' else None)
            domain = select_rounds(modeled, loop, common, limit=integration_limit,
                                   occurrence_predicates=residual) if not issues else None
            count = domain.count if domain else None
            represented = Fraction(count) * Fraction(*op.cost_weight) if count is not None and op.cost_weight else None
            if domain and source:
                totals, average, variable, findings = integrate(source, modeled, loop, domain, common, integration_limit, logical_audit)
                issues.extend(findings)
                if domain.possible_value_work:
                    assumptions.append(('possible_declared_value_work', tuple(
                        (g.path, g.polarity, str(g.effective_expression)) for g in op.operand_guards)))
            else:
                totals, average, variable = prototype(source) if source else (), prototype(source) if source else (), None
            basis = 'possible_declared_value_work' if assumptions else 'declared_operation_work'
        row = WorkRow(op.instance_id, op.source_operation_id, op.role_ref, phase, axis_refs,
            coordinates, loop.loop_ref if loop else None, count, rational(represented), op.cost_weight,
            totals, average, variable, basis, tuple(assumptions), tuple(dict.fromkeys(issues)), tuple(logical_audit))
        rows.append(row); groups[key].append(row)

    aggregates = []
    for key, members in groups.items():
        source, tasks, task_issues = specs[key]
        issues = list(task_issues)
        if any(r.task_coordinates is None or r.task_coordinates not in tasks for r in members
               if r.invocation_count != 0 and not r.basis.startswith('zero_work')):
            issues.append('workload_row_outside_owned_task_domain')
        template = prototype(source) if source else ()
        totals, means = [], []
        for index, q in enumerate(template):
            values = [r.total_quantities[index].value for r in members]
            total = None if any(v is None for v in values) else fsum(values)
            totals.append(replace(q, value=total))
            means.append(replace(q, value=total/len(tasks) if total is not None and tasks and not issues else None))
        def sum_counts(field, fraction=False):
            values = [getattr(r, field) for r in members]
            if any(v is None for v in values):return None
            return sum((Fraction(*v) if fraction else v for v in values), Fraction() if fraction else 0)
        distribution = []
        for task in tasks:
            amounts = []
            for index in range(len(template)):
                values = [r.total_quantities[index].value for r in members if r.task_coordinates==task]
                amounts.append(None if any(v is None for v in values) else fsum(values))
            distribution.append(tuple(amounts))
        nonuniform = (None if any(q.value is None for q in totals) or issues else len(set(distribution))>1)
        aggregates.append(SourceTotal(*key, tasks, tuple(r.instance_id for r in members),
            sum_counts('invocation_count'), rational(sum_counts('represented_count', True)),
            tuple(totals), tuple(means), nonuniform, source.fact.attributes if source else (), tuple(issues),
            source.fact.family if source else 'unknown', source.fact.name if source else ''))
    instantiated = set(source_map[o.instance_id] for o in prepared.operations)
    aggregate_indices = {(s.source_id,s.role_ref,s.phase,s.task_axes):i for i,s in enumerate(aggregates)}
    for old in scope.operations:
        if old.instance_id in instantiated:
            continue
        axes, phase = owners[old.instance_id]
        key = (old.source_operation_id, old.role_ref, phase or 'outside_loop', tuple(a.source_ref for a in axes))
        source = declared.get(old.source_operation_id)
        tasks, issues = owned_tasks(scope, axes)
        if tasks:
            issues += ('source_work_instance_missing',)
        zero = not issues and not tasks
        totals = prototype(source, 0. if zero else None) if source else ()
        if key in aggregate_indices:
            if not zero:
                i = aggregate_indices[key]
                previous = aggregates[i]
                aggregates[i] = replace(previous, invocation_count=None, represented_count=None,
                    total_quantities=prototype(source) if source else (),
                    mean_task_quantities=prototype(source) if source else (), task_nonuniform=None,
                    issues=tuple(dict.fromkeys(previous.issues+issues)))
            continue
        aggregate_indices[key] = len(aggregates)
        aggregates.append(SourceTotal(*key, tasks, (), 0 if zero else None, (0,1) if zero else None,
            totals, prototype(source) if source else (), False if zero else None,
            source.fact.attributes if source else (), issues or (() if source else ('workload_fact_missing',)),
            source.fact.family if source else 'unknown', source.fact.name if source else ''))
    return WorkLedger(scope.scope_id, tuple(rows), tuple(aggregates),
                      tuple(o.instance_id for o in prepared.incoming_operations))


def project_ws_work(workload, execution):
    common = common_bindings(execution)
    return tuple(build_ledger(scope, workload, common) for scope in execution.ws_scopes)
