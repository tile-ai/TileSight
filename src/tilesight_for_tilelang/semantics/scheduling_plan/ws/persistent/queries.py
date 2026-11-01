"""Bind task protocol operands using P1's exact domain ledger.

The source protocol registry owns addresses and operation semantics. This pass
only re-queries its scalar requests under task contexts, retaining identities.
"""
from dataclasses import replace
from .contracts import TaskProtocol
from .query_facts import loop_domain_facts, task_query_context
from ....expression_query import ExpressionResolver


def rebind_protocol(protocol, op, context, resolver, facts):
    """Preserve registry identities while updating only indexed scalar facts."""
    from tilelang import tvm
    t=tvm.tirx
    env={b.variable:t.IntImm(b.variable.dtype,b.actual_value)
         for b in op.bindings if b.actual_value is not None}
    issues=[x for x in protocol.issues if x[0]!='protocol_operand_unresolved']
    scalars=[]
    for scalar in protocol.scalars:
        bound=scalar
        if protocol.activation!='inactive' and scalar.query is not None:
            query=resolver.resolve(scalar.query.request,context,ws_loop_domains=facts,
                protected_coordinates=tuple(a.variable for a in op.context.context.axes
                    if a.variable not in context.fixed_coordinates),
                assumptions=tuple(p.value for p in op.context.context.predicates))
            value=query.value if query.status in ('constant','symbolic') else None
            if isinstance(value,t.PrimExpr):
                value=tvm.arith.Analyzer().simplify(t.stmt_functor.substitute(value,env))
            bound=replace(scalar,value=value,status=query.status,reasons=query.reasons,query=query)
        if bound.status not in ('constant','symbolic','inactive'):
            issues.append(('protocol_operand_unresolved',bound.path,bound.reasons))
        scalars.append(bound)
    by_path={s.path:s for s in scalars}
    addresses=tuple((path,replace(address,indices=tuple(by_path[s.path] for s in address.indices)))
                    for path,address in protocol.addresses)
    return replace(protocol,scalars=tuple(scalars),addresses=addresses,issues=tuple(issues))


def prepare_task_queries(scope, nodes, index):
    if index is None or not scope.persistent_candidates:
        return scope.persistent_candidates
    from tilelang import tvm
    t=tvm.tirx
    resolver=ExpressionResolver(index)
    operations={o.instance_id:o for o in scope.operations}
    inputs={p.operation_ref:p for p in scope.protocol_inputs}
    candidates=[]
    for candidate in scope.persistent_candidates:
        facts=loop_domain_facts(candidate,nodes,index)
        domains={d.role_ref:d for d in candidate.domains}
        tasks=[];incomplete=candidate.status=='incomplete_candidate'
        for role in candidate.roles:
            domain=domains.get(role.role_ref)
            if domain is None or domain.status!='complete':
                incomplete=True
                continue
            # Setup/finalization/incoming work is outside the task envelope.
            refs=tuple(dict.fromkeys(ref for region in role.regions for ref in region.operation_refs))
            for row in domain.instances:
                if row.status!='active':continue
                protocols=[];contexts=[]
                for ref in refs:
                    if ref not in inputs:continue
                    op=operations[ref];protocol=inputs[ref]
                    context=task_query_context(op,role,row)
                    protocols.append(rebind_protocol(protocol,op,context,resolver,facts))
                    contexts.append((ref,op.source_operation_id,op.predicates))
                status='operands_with_gaps' if any(p.issues for p in protocols) else 'operands_prepared'
                task_ref=candidate.candidate_id+':task:'+role.role_ref+':'+','.join(map(str,row.coordinates))
                tasks.append(TaskProtocol(task_ref,role.role_ref,row.coordinates,row.inner_minimum,
                    row.inner_extent,tuple(protocols),tuple(contexts),status))
        state=('partial' if incomplete or any(t.status=='operands_with_gaps' for t in tasks)
               else 'operands_prepared')
        candidates.append(replace(candidate,task_protocols=tuple(tasks),task_query_state=state,
            query_domains=tuple((f.fact_id,f.loop_source.node_id,f.outer_coordinates,f.minimum,f.extent) for f in facts)))
    return tuple(candidates)
