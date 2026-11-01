"""Translate P1 task domains into exact, snapshot-owned WS query inputs."""
from ....contracts import QueryLoopDomain
from ....scoped_context import restore_expressions


def loop_domain_facts(candidate, source_nodes, index):
    from tilelang import tvm
    t=tvm.tirx
    by_path={n.occurrence:n for n in source_nodes}
    coordinates={d.source:d for d in index.definitions if d.kind=='coordinate'}
    symbols={s.symbol_id:s.variable for s in index.symbols}
    coordinate_vars={symbols[d.symbol_id]:d.definition_id for d in coordinates.values()}
    roles={r.role_ref:r for r in candidate.roles}
    facts=[];seen=set()

    def integer(value,env):
        if type(value) is int:return value
        if value is None:return None
        result=tvm.arith.Analyzer().simplify(t.stmt_functor.substitute(value,env))
        return int(result) if isinstance(result,t.IntImm) else None

    for domain in candidate.domains:
        if domain.status!='complete':continue
        role=roles[domain.role_ref]
        node=by_path[role.inner_occurrence]
        context=restore_expressions(node.context.expressions)
        # Include the selected CTA, not merely the local task ordinals.
        fixed={coordinate_vars[v]:int(x) for v,x in context.fixed_coordinates.items()
               if v in coordinate_vars and isinstance(x,t.IntImm)}
        for row in domain.instances:
            if row.status!='active':continue
            env=dict(context.fixed_coordinates); prefix=dict(fixed)
            entries=[]
            for axis,actual in zip(role.task_axes,row.coordinates):
                axis_node=by_path[axis.occurrence]
                minimum,extent=integer(axis.minimum,env),integer(axis.extent,env)
                if minimum is not None and extent is not None:
                    entries.append((axis_node.source,tuple(sorted(prefix.items())),minimum,extent))
                definition=coordinates.get(axis_node.source)
                if definition is None:break
                prefix[definition.definition_id]=actual
                env[axis.variable]=t.IntImm(axis.variable.dtype,actual)
            else:
                entries.append((node.source,tuple(sorted(prefix.items())),row.inner_minimum,row.inner_extent))
            for source,bindings,minimum,extent in entries:
                key=(source,bindings,minimum,extent)
                if key in seen:continue
                seen.add(key)
                facts.append(QueryLoopDomain(candidate.candidate_id+':domain:'+str(len(facts)),
                    node.context.ws_scope,source,bindings,minimum,extent,index))
    return tuple(facts)


def task_query_context(operation, role, row):
    from tilelang import tvm
    context=restore_expressions(operation.context.context.expressions)
    context.fixed_coordinates.update({axis.variable:tvm.tirx.IntImm(axis.variable.dtype,value)
        for axis,value in zip(role.task_axes,row.coordinates)})
    return context
