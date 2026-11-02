"""Evaluate original P1 count requests without materializing task operation trees."""
from dataclasses import replace
from fractions import Fraction
from .contracts import TaskCount, OperationCounts, CountTable
from ..ws_ledger.domains import bound_environment, select_rounds
from ...scheduling_plan.ws.template.population import describe_population


def ratio(value):
    return None if value is None else (value.numerator, value.denominator)


def summarize(samples):
    """Zero tasks are distinct from unresolved counts and zero-count tasks."""
    values = [None if s.represented is None else Fraction(*s.represented) for s in samples]
    if any(v is None for v in values):
        return None, None, None
    total = sum(values, Fraction())
    return ratio(total), ratio(total / len(values)) if values else None, len(set(values)) > 1


def _depends(expressions, variables, environment):
    from tilelang import tvm
    t = tvm.tirx
    analyzer = tvm.arith.Analyzer()
    substitutions = {v: t.const(n, v.dtype) for v, n in environment.items()}
    unknown = False
    for expression in expressions:
        if type(expression) in (int, bool):
            continue
        if not isinstance(expression, t.PrimExpr):
            unknown = True
            continue
        expression = analyzer.simplify(t.stmt_functor.substitute(expression, substitutions))
        found = []
        t.stmt_functor.post_order_visit(expression,
            lambda x: found.append(x) if isinstance(x, t.Var) else None)
        if any(v.same_as(axis) for v in found for axis in variables):
            return True
    return None if unknown else False


def build_count_table(scope, workload, common=(), *, integration_limit=65536):
    """Read one original scope. ExactTaskView and representative selection are unused."""
    if not scope.persistent_candidates:
        return CountTable(scope.scope_id,(),applicability='not_applicable_no_outer_task')
    population = describe_population(scope)
    owners = {o.owner_id:o for o in population.owners}
    components = {c.component_id:c for c in population.components}
    roles = {r.role_ref:r for c in scope.persistent_candidates for r in c.roles}
    domains = {d.role_ref:d for c in scope.persistent_candidates for d in c.domains}
    axis_occurrences = {a.occurrence for r in roles.values() for a in r.task_axes}
    loops = {l.loop_ref:l for l in scope.loops}
    sources = {s.source_id:s for s in workload.operations}
    membership = {}

    def visit(node, stack=(), dead=False):
        dead |= node.activation == 'inactive'
        for identity in node.operations:
            if identity in membership:
                raise ValueError('duplicate WS count request: ' + identity)
            membership[identity] = (stack, dead)
        if node.kind == 'role_loop' and node.occurrence not in axis_occurrences:
            stack += (node.loop_ref,)
        for _, child in node.children:
            visit(child, stack, dead)
    visit(scope.root)
    if set(membership) != set(components):
        raise ValueError('WS count requests differ from original P1 inventory')
    rows = []
    for op in scope.operations:
        component = components[op.instance_id]
        role = roles.get(op.role_ref)
        axes = tuple(a for a in role.task_axes if len(op.site.occurrence)>len(a.occurrence)
                     and op.site.occurrence[:len(a.occurrence)]==a.occurrence) if role else ()
        owner = owners[component.owner_ref]
        owner_lineage = {op.role_ref}
        cursor = owner
        while cursor is not None:
            owner_lineage.add(cursor.owner_id)
            cursor = owners.get(cursor.parent_ref)
        stack, dead = membership[op.instance_id]
        loop = loops[stack[0]] if len(stack)==1 else None
        source = sources.get(op.source_operation_id)
        # Protocol work is zero; its credits and participant counts are never averaged.
        if source is not None and not source.fact.quantities and not source.issues:
            continue
        base = bound_environment(op, common)
        expressions = ((loop.effective_minimum, loop.effective_extent) if loop else ()) + tuple(
            p[0] for p in op.predicates) + tuple(g.effective_expression for g in op.operand_guards)
        dependent = _depends(expressions, tuple(a.variable for a in axes), base) if axes else False
        formula = ('sum(selected(n), n in [%s, %s + %s))' %
                   (loop.effective_minimum, loop.effective_minimum, loop.effective_extent)
                   if loop else 'selected_once')
        if op.predicates or op.operand_guards:
            formula += '; predicates=' + repr(tuple((str(p[0]),p[1]) for p in op.predicates) + tuple(
                (str(g.effective_expression),g.polarity) for g in op.operand_guards))
        domain = domains.get(op.role_ref)
        task_rows = {r.coordinates:r for r in domain.instances} if domain else {}
        issues = []
        if len(stack)>1: issues.append('task_count_nested_retained_loop')
        if source is None: issues.append('workload_fact_missing')
        # A missing population is not an empty population.
        if any(ref in owner_lineage for ref,_ in population.issues):
            issues.append('task_count_owner_unresolved')
        samples = []
        for coordinate in owner.coordinates:
            env = base | {a.variable:k for a,k in zip(axes,coordinate)}
            local_loop = loop
            local_op = replace(op,activation='inactive') if dead else op
            task = task_rows.get(coordinate) if role and len(axes)==len(role.task_axes) else None
            if task is not None and task.status.startswith('inactive'):
                local_op = replace(op,activation='inactive')
            elif task is not None and loop is not None and loop.loop_ref==role.inner_loop_ref:
                local_loop = replace(loop,effective_minimum=task.inner_minimum,effective_extent=task.inner_extent)
            selected = select_rounds(local_op,local_loop,env,limit=integration_limit) if not issues else None
            count = selected.count if selected else None
            findings = list(issues) + list(selected.issues if selected else ())
            weight = Fraction(*op.cost_weight) if op.cost_weight else None
            if weight is None: findings.append('task_count_weight_unresolved')
            assumptions = (('possible_declared_value_work', tuple(
                (g.path,g.polarity,str(g.effective_expression)) for g in op.operand_guards)),) if selected and selected.possible_value_work else ()
            samples.append(TaskCount(coordinate,count,ratio(count*weight) if count is not None and weight is not None else None,
                                     tuple(dict.fromkeys(findings)),assumptions))
        total, mean, variable = summarize(samples)
        if 'task_count_owner_unresolved' in issues:
            total, mean, variable = None, None, None
        issues.extend(i for s in samples for i in s.issues)
        rows.append(OperationCounts(op.instance_id,op.source_operation_id,op.role_ref,component.owner_ref,
            component.phase,component.serial_coordinates,tuple(a.source_ref for a in axes),loop.loop_ref if loop else None,formula,dependent,
            tuple(samples),total,mean,variable,tuple(dict.fromkeys(issues))))
    return CountTable(scope.scope_id,tuple(rows),population.issues)
