"""Reduce finite task axes; preserve each inner pipeline and one barrier scope.

This is exact instance preparation, not a workload approximation. Only P1
queries the immutable source index. P2 receives a self-contained prepared view.
"""
from dataclasses import replace
from .contracts import ExactTaskView
from .query_facts import loop_domain_facts
from .queries import rebind_protocol
from .participants import bind_participants
from ..contracts import PreparedNode
from ...contracts import IterationBinding, PlanDiagnostic
from ....contracts import ExpressionQuery
from ....expression_query import ExpressionResolver
from ....scoped_context import restore_expressions
from ....ws_query_domains import select_domain


def normalize_tasks(scope, nodes, index):
    if not scope.persistent_candidates:
        return None
    if index is None:
        return ExactTaskView('partial',diagnostics=(('task_query_index_missing',),))
    from tilelang import tvm
    t=tvm.tirx;analyzer=tvm.arith.Analyzer();resolver=ExpressionResolver(index)
    candidates=scope.persistent_candidates
    if any(c.status!='structural_candidate' or any(d.status!='complete' for d in c.domains) for c in candidates):
        return ExactTaskView('partial',diagnostics=(('task_domain_or_candidate_incomplete',),))
    facts=tuple(f for c in candidates for f in loop_domain_facts(c,nodes,index))
    axes={a.occurrence:a for c in candidates for r in c.roles for a in r.task_axes}
    inners={r.inner_occurrence:r for c in candidates for r in c.roles}
    domains={(d.role_ref,row.coordinates):row for c in candidates for d in c.domains for row in d.instances}
    source_ops={o.instance_id:o for o in scope.operations}
    source_protocols={p.operation_ref:p for p in scope.protocol_inputs}
    source_loops={l.loop_ref:l for l in scope.loops}
    new_ops=[];new_protocols=[];new_loops=[];op_map=[];loop_map=[];axis_map=[]
    node_map={};findings=[];condition_ok={};condition_cache={};node_count=0

    def env(bindings):
        return {b.variable:t.IntImm(b.variable.dtype,b.actual_value)
                for b in bindings if b.actual_value is not None}

    def context(node, bindings):
        ctx=restore_expressions(node.context.expressions)
        ctx.fixed_coordinates.update(env(bindings))
        return ctx

    def substitute(expr,bindings):
        return analyzer.simplify(t.stmt_functor.substitute(expr,env(bindings))) if isinstance(expr,t.PrimExpr) else expr

    def integer(expr):
        return int(expr) if isinstance(expr,t.IntImm) or type(expr) in (int,bool) else None

    def coordinates(bindings):
        return tuple((b.source_loop,b.actual_value) for b in bindings)

    def merge_bindings(node,existing,additional):
        result=list(existing);known={b.variable:b for b in existing}
        for binding in additional:
            previous=known.get(binding.variable)
            if previous is None:
                result.append(binding);known[binding.variable]=binding
            elif previous.actual_value!=binding.actual_value:
                issue(node,'persistent_task_binding_conflict')
        return tuple(result)

    def issue(node,code):
        findings.append(PlanDiagnostic(code,node.node_id,node.original.source.node_id,code))

    def condition(node,bindings,dead):
        if dead:return substitute(node.condition,bindings)
        key=(node.original.source,coordinates(bindings))
        if key in condition_cache:return condition_cache[key]
        uid=resolver.by_operand.get((node.original.source,'condition'))
        value=substitute(node.condition,bindings)
        if uid is not None:
            ctx=context(node.original,bindings)
            query=resolver.resolve(ExpressionQuery(uid,'ws-task-condition',node.occurrence,
                ws_scope=node.original.context.ws_scope),ctx,ws_loop_domains=facts,
                protected_coordinates=tuple(a.variable for a in node.original.context.axes
                    if a.variable not in ctx.fixed_coordinates))
            value=query.value if query.status in ('constant','symbolic') else None
            value=substitute(value,bindings)
        condition_cache[key]=value
        condition_ok.setdefault(node.original.source.node_id,[]).append(value is not None)
        if value is None:issue(node,'persistent_task_condition_unresolved')
        return value

    def operand_guards(op,bindings,dead):
        if dead:return op.operand_guards
        ctx=context(op.context,bindings);result=[]
        for guard in op.operand_guards:
            if guard.query is None:
                result.append(guard);continue
            query=resolver.resolve(guard.query.request,ctx,ws_loop_domains=facts,
                protected_coordinates=tuple(a.variable for a in op.context.context.axes
                    if a.variable not in ctx.fixed_coordinates))
            value=substitute(query.value,bindings) if query.status in ('constant','symbolic') else None
            status='prepared' if value is not None else guard.status if guard.status=='conservative_union' else 'unresolved'
            result.append(replace(guard,query=query,expression=query.value,effective_expression=value,
                                  status=status,reasons=() if value is not None else query.reasons))
        return tuple(result)

    def copy_operations(node,owner,bindings,predicates,dead):
        result=[]
        for old_id in node.operations:
            old=source_ops[old_id];identity=scope.scope_id+':task-operation:'+str(len(new_ops))
            combined=merge_bindings(node,old.bindings,bindings)
            guards=operand_guards(old,combined,dead)
            inactive=dead or old.activation=='inactive' or any(
                g.polarity is not None and integer(g.effective_expression) is not None
                and bool(integer(g.effective_expression))!=g.polarity for g in guards)
            op=replace(old,instance_id=identity,owner=owner,bindings=combined,
                predicates=predicates,operand_guards=guards,activation='inactive' if inactive else old.activation,
                participants=old.participants if inactive else bind_participants(old.context,combined,predicates),
                sync_arguments=tuple(substitute(x,combined) for x in old.sync_arguments))
            new_ops.append(op);result.append(identity)
            op_map.append((identity,old_id,old.source_operation_id,coordinates(bindings)))
            if old_id in source_protocols:
                protocol=replace(source_protocols[old_id],activation=op.activation)
                if not inactive:
                    protocol=rebind_protocol(protocol,op,context(old.context,combined),resolver,facts)
                new_protocols.append(replace(protocol,operation_ref=identity))
        return tuple(result)

    def visit(node,bindings=(),predicates=(),dead=False):
        nonlocal node_count
        identity=scope.scope_id+':task-node:'+str(node_count);node_count+=1
        node_map.setdefault(node.node_id,[]).append(identity)
        bindings=merge_bindings(node,node.bindings,bindings)
        dead|=node.activation=='inactive'
        own=copy_operations(node,identity,bindings,predicates,dead)
        axis=axes.get(node.occurrence)
        if axis is not None and not dead:
            ctx=context(node.original,bindings)
            domain=select_domain(facts,node.original.context.ws_scope,node.original.source,(),
                ctx.fixed_coordinates,resolver.definitions,resolver.symbols,index)
            if domain is None:
                issue(node,'persistent_task_axis_domain_missing')
                return replace(node,node_id=identity,operations=own,children=(),kind='unresolved_loop')
            children=[]
            axis_map.append((identity,node.node_id,coordinates(bindings),domain.minimum,domain.extent))
            for i in range(domain.minimum,domain.minimum+domain.extent):
                binding=IterationBinding(axis.source_ref,axis.occurrence,axis.variable,domain.minimum,
                    domain.extent,i-domain.minimum,domain.extent,i)
                for label,child in node.children:
                    children.append((str(i)+':'+label,visit(child,bindings+(binding,),predicates,dead)))
            return replace(node,node_id=identity,kind='sequence',loop_ref=None,operations=own,children=tuple(children),bindings=bindings)
        loop_ref=node.loop_ref
        if node.kind=='role_loop':
            old=source_loops[node.loop_ref];role=inners.get(node.occurrence)
            values=env(bindings)
            key=tuple(int(values[a.variable]) for a in role.task_axes) if role and all(a.variable in values for a in role.task_axes) else None
            row=domains.get((role.role_ref,key)) if role else None
            if role is not None and row is None and not dead:
                issue(node,'persistent_inner_domain_missing')
            minimum=row.inner_minimum if row and row.status=='active' else substitute(old.effective_minimum,bindings)
            count=row.inner_extent if row and row.status=='active' else substitute(old.effective_extent,bindings)
            if row is not None and row.status=='inactive':count=0
            loop_ref=old.loop_ref+':task:'+str(len(new_loops))
            ordinal=t.Var('ws_task_round_'+str(len(new_loops)),old.ordinal.dtype)
            new_loops.append(replace(old,loop_ref=loop_ref,ordinal=ordinal,source_coordinate=None if minimum is None else minimum+ordinal,
                effective_minimum=minimum,effective_extent=count,
                activation='inactive' if dead or integer(count)==0 else old.activation))
            loop_map.append((loop_ref,old.loop_ref,coordinates(bindings),minimum,count))
            dead|=integer(count)==0
        value=condition(node,bindings,dead) if node.kind in ('guarded_group','participant_group') else substitute(node.condition,bindings)
        known=integer(value)
        children=[]
        for label,child in node.children:
            guarded=node.kind in ('guarded_group','participant_group') and label in ('then','else')
            child_dead=dead or guarded and known is not None and bool(known)!=(label=='then')
            guards=predicates+((value,label=='then',node.occurrence,node.condition_kind),) if guarded else predicates
            children.append((label,visit(child,bindings,guards,child_dead)))
        return replace(node,node_id=identity,loop_ref=loop_ref,operations=own,children=tuple(children),bindings=bindings,
                       condition=value,activation='inactive' if dead else node.activation)

    root=visit(scope.root,predicates=scope.inherited_predicates)
    covered={a.prepared_loop_ref for a in axes.values()}|{r.inner_loop_ref for r in inners.values()}
    retired=[];retained=[]
    for diagnostic in scope.diagnostics:
        resolved=(diagnostic.code in ('ws_nested_handoff_carriers','ws_multiple_recurrent_loops_per_role')
                  and all(l.loop_ref in covered for l in scope.loops) and not findings)
        resolved|=(diagnostic.code=='ws_condition_unresolved' and condition_ok.get(diagnostic.source)
                   and all(condition_ok[diagnostic.source]))
        (retired if resolved else retained).append(diagnostic)
    roles=tuple(replace(r,loop_refs=tuple(l.loop_ref for l in new_loops if l.role_ref==r.role_ref),
        operation_refs=tuple(o.instance_id for o in new_ops if o.role_ref==r.role_ref),
        fragment_refs=tuple(x for ref in r.fragment_refs for x in node_map.get(ref,()))) for r in scope.roles)
    normalized=replace(scope,root=root,roles=roles,loops=tuple(new_loops),operations=tuple(new_ops),
        protocol_inputs=tuple(new_protocols),persistent_candidates=(),persistent_normalization=None,
        synchronization_refs=tuple(new for new,old,_,_ in op_map if old in scope.synchronization_refs),
        handoff_groups=tuple(replace(g,loop_refs=tuple(new for new,old,_,_,_ in loop_map if old in g.loop_refs))
                             for g in scope.handoff_groups),
        handoff_endpoints=tuple(replace(e,operation_ref=new) for e in scope.handoff_endpoints
            for new,old,_,_ in op_map if old==e.operation_ref),
        diagnostics=tuple(retained+findings))
    return ExactTaskView('partial' if findings else 'prepared',normalized,tuple(op_map),tuple(loop_map),
                         tuple(axis_map),tuple(findings),tuple(retired))
