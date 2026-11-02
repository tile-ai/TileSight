"""Finite outer-task coordinates; no inner-loop replay or protocol averaging."""
from dataclasses import replace
from fractions import Fraction
from .contracts import TaskInstance, TaskDomain, TaskAxisPopulation


def prepare_domains(candidates, source_nodes, *, enumeration_limit=4096):
    from tilelang import tvm
    from ....operations import pure_value_call, _op_name
    t = tvm.tirx
    if enumeration_limit < 1:
        raise ValueError('task enumeration limit must be positive')
    by_path = {n.occurrence:n for n in source_nodes}

    def domain(role):
        inner = by_path[role.inner_occurrence]
        thread_vars = {a.variable for a in inner.context.axes if a.execution == 'thread'}
        analyzer = tvm.arith.Analyzer()
        rows, evaluations = [], 0
        axis_populations = []

        def value(expression, env):
            if expression is None:
                return None
            if type(expression) in (int,bool):
                return int(expression)
            simplified = analyzer.simplify(t.stmt_functor.substitute(expression, env))
            return int(simplified) if isinstance(simplified,t.IntImm) else None

        def variables(expression):
            found=set()
            pure=True
            def inspect(node):
                nonlocal pure
                if isinstance(node,t.Var):
                    found.add(node)
                elif isinstance(node,t.BufferLoad) or isinstance(node,t.Call) and not pure_value_call(_op_name(node)):
                    pure=False
            if isinstance(expression,t.PrimExpr):
                t.stmt_functor.post_order_visit(expression,inspect)
            return found,pure

        def disposition(env):
            unresolved=[]
            for path, polarity, kind, expression in role.task_conditions:
                # Pure participant selection is already owned by the role.
                # A mixed predicate must be evaluated or reported, not erased.
                deps,pure=variables(expression)
                if kind=='participant' and expression is not None and pure and deps and deps<=thread_vars:
                    continue
                selected=value(expression,env)
                if selected is not None and bool(selected)!=polarity:
                    return False,()
                if selected is None:
                    unresolved.append(('task_condition_unresolved',path))
            return (None,tuple(unresolved)) if unresolved else (True,())

        def visit(depth, coordinates, env):
            nonlocal evaluations
            selected,reasons=disposition(env)
            if selected is False:
                rows.append(TaskInstance(coordinates,'inactive' if depth==len(role.task_axes) else 'inactive_prefix'))
                if depth < len(role.task_axes):
                    axis_populations.append(TaskAxisPopulation(role.task_axes[depth].occurrence,
                        coordinates, None, None, 'inactive'))
                return
            if depth==len(role.task_axes):
                if selected is None:
                    rows.append(TaskInstance(coordinates,'unresolved',reasons=reasons))
                    return
                minimum=value(inner.loop.minimum.value,env)
                extent=value(inner.loop.extent.value,env)
                if minimum is None or extent is None or extent<0:
                    rows.append(TaskInstance(coordinates,'unresolved',reasons=('inner_domain_unresolved',)))
                else:
                    rows.append(TaskInstance(coordinates,'active',minimum,extent))
                return
            axis=role.task_axes[depth]
            minimum,extent=value(axis.minimum,env),value(axis.extent,env)
            if minimum is None or extent is None or extent<0:
                rows.append(TaskInstance(coordinates,'unresolved',reasons=(('task_axis_unresolved',axis.occurrence),)))
                return
            # Record this level even when it has no children. Parent execution
            # counts must not be reconstructed from the surviving leaf rows.
            axis_populations.append(TaskAxisPopulation(axis.occurrence, coordinates, minimum, extent))
            for index in range(minimum,minimum+extent):
                if evaluations>=enumeration_limit:
                    rows.append(TaskInstance(coordinates,'unresolved',reasons=('task_enumeration_budget',)))
                    return
                evaluations+=1
                visit(depth+1,coordinates+(index,),env|{axis.variable:t.IntImm(axis.variable.dtype,index)})

        visit(0,(),{})
        complete=not any(row.status=='unresolved' for row in rows)
        active=[r for r in rows if r.status=='active']
        count=len(active) if complete else None
        total=sum(r.inner_extent for r in active) if complete else None
        mean=Fraction(total,count) if count else None
        return TaskDomain(role.role_ref,tuple(a.occurrence for a in role.task_axes),tuple(rows),
            'complete' if complete else 'partial', count,total,
            (mean.numerator,mean.denominator) if mean is not None else None,
            len({r.inner_extent for r in active})>1 if complete else None, enumeration_limit, tuple(axis_populations))

    return tuple(replace(c,domains=tuple(domain(role) for role in c.roles)) for c in candidates)
