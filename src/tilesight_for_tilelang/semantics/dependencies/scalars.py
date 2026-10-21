"""Control-state exits for the one recursive visitor, not a dependency resolver."""

from dataclasses import replace

from ...errors import Refusal
from ..loops import escaped_scalar_addresses, escaped_scalars, scalar_writes
from .domains import constant, resolve
from .regions import _same, _true
from .evaluation_scope import scope_for


def eligible(buffer, context):
    from tilelang import tvm
    return (buffer.data not in context.data_buffers and str(buffer.scope())=='local.var'
            and str(buffer.dtype).startswith(('int','uint','bool'))
            and all(isinstance(n,tvm.tirx.IntImm) and int(n)==1 for n in buffer.shape))


def invalidate(context, buffers, reason):
    result=context.fork()
    for buffer in buffers:
        if eligible(buffer,result):
            result.invalidate_scalar(buffer,reason)
    return result


def effects(tree, context):
    """Potential writes/address escape only; no interpretation or writer search."""
    stores=scalar_writes(tree,context.data_buffers)
    buffers={key:sites[0].statement.buffer for key,sites in stores.items()
             if eligible(sites[0].statement.buffer,context)}
    tracked={**context.scalar_buffers,**buffers}
    for key in escaped_scalars(tree,tracked,context.vmap):
        if eligible(tracked[key],context):buffers[key]=tracked[key]
    return tuple(buffers.values())


def evaluation_exit(node, context, expressions):
    """Apply address escape for exactly the operands evaluated at this boundary."""
    tracked=context.scalar_buffers
    escaped=escaped_scalar_addresses(expressions,tracked,context.vmap)
    # A pointer-valued binding is outside the value substitution vocabulary.
    # Retire the referenced scalar fact at this boundary instead of losing an
    # alias and then treating a subsequent call as harmless.
    if node.kind=='binding' and str(node.attribute('var').dtype)=='handle':
        from tilelang import tvm
        def referenced(part):
            if isinstance(part,tvm.tirx.Var) and part in tracked:escaped.add(part)
        tvm.tirx.stmt_functor.post_order_visit(node.attribute('value'),referenced)
    return invalidate(context,(tracked[key] for key in escaped),
                      node.source.node_id+':private_scalar_address_escaped')


def evaluation_operands(node, domain):
    """Leaf evaluation boundary, shared by scalar effects and sync inventory."""
    if node.kind in ('evaluate','binding'):
        return (node.attribute('value'),)
    if node.kind == 'store':
        stmt = node.statement
        predicate = getattr(stmt,'predicate',None)
        conditions = () if predicate is None else (predicate,)
        if predicate is not None and constant(predicate,domain) == 0:
            return conditions
        return tuple(stmt.indices)+(stmt.value,)+conditions
    return ()


def store_exit(node, domain):
    stmt=node.statement
    predicate=getattr(stmt,'predicate',None)
    enabled=1 if predicate is None else constant(predicate,domain)
    if enabled==0:return domain.expression_context.fork(),()
    # Calls in a store RHS may escape another tracked scalar too. Do not keep
    # that scalar's old value merely because the destination is a data buffer.
    operands=evaluation_operands(node,domain)
    context=evaluation_exit(node,domain.expression_context,operands)
    domain=replace(domain,expression_context=context)
    if not eligible(stmt.buffer,context):return context.fork(),()
    reason=''
    if enabled!=1:
        reason='scalar_store_predicate_not_interpreted'
    elif any(constant(index,domain)!=0 for index in stmt.indices):
        reason='scalar_store_index_not_interpreted'
    else:
        try:
            context.fork().scalar_store_enabled(stmt)
            value,reason=resolve(stmt.value,domain)
        except Refusal as error:
            value,reason=None,'scalar_store_not_interpreted:'+error.code
        if not reason:
            result=context.fork()
            result.assign_scalar(stmt.buffer,value,evaluation_scope=scope_for(domain),
                                 provenance=stmt.value)
            return result,()
    reason=node.source.node_id+':'+reason
    return invalidate(context,(stmt.buffer,),reason),(reason,)


def export(parent, child, *, excluded=(), leaving_variables=()):
    """Import only expanded scalar facts; restore lexical/range ownership."""
    from tilelang import tvm
    t=tvm.tirx
    result=parent.fork()
    local_vars=tuple(v for v in child.ranges if v not in parent.ranges)+tuple(
        v for v in child.vmap if v not in parent.vmap)+tuple(leaving_variables)
    for key in child.writes:
        if key in excluded or key not in child.scalar_buffers:continue
        buffer=child.scalar_buffers[key]
        reason=child.unknown_loads.get(key,'scalar_exit_value_not_interpreted')
        value=None
        if key in child.loads and key not in child.unknown_loads:
            try:
                value=child.symbolic(child.loads[key])
                # Only coordinates leaving this scope may become constants.
                # Retained parent coordinates must survive a nested exit.
                exiting = {v: child.ranges[v].min for v in local_vars
                           if v in child.ranges and isinstance(child.ranges[v].extent, t.IntImm)
                           and int(child.ranges[v].extent) == 1}
                value=result.symbolic(t.stmt_functor.substitute(value, exiting))
            except Refusal as error:
                reason='scalar_exit_not_interpreted:'+error.code
            if value is not None:
                variables=[]
                t.stmt_functor.post_order_visit(value,
                    lambda n:variables.append(n) if isinstance(n,t.Var) else None)
                if any(any(_same(v,w) for w in local_vars) or v in child.unknown_values for v in variables):
                    value=None;reason='scalar_exit_retains_local_coordinate_or_unknown_value'
        if value is None:
            result.invalidate_scalar(buffer,reason)
        else:
            result.scalar_buffers[key]=buffer
            result.loads[key]=value
            result.unknown_loads.pop(key,None)
            result.definitions[key]=child.definitions.get(key)
            result.writes.add(key)
    return result


def merge(parent, exits):
    """Equal-only continuation, no conditional Select or participant guessing."""
    from tilelang import tvm
    if not exits:return parent.fork()
    normalized=[export(parent,child) for child in exits]
    result=parent.fork()
    buffers={key:buffer for child in normalized for key,buffer in child.scalar_buffers.items()}
    for key,buffer in buffers.items():
        known=all(key in child.loads and key not in child.unknown_loads for child in normalized)
        values=[child.loads[key] for child in normalized] if known else ()
        equal=known and all(tvm.ir.structural_equal(values[0],value) or
            (str(values[0].dtype)==str(value.dtype) and _true(values[0]==value,parent))
            for value in values[1:])
        if not equal:
            result.invalidate_scalar(buffer,'scalar_branch_exit_not_uniform')
            continue
        result.scalar_buffers[key]=buffer
        result.loads[key]=values[0]
        result.unknown_loads.pop(key,None)
        definitions=[child.definitions.get(key) for child in normalized]
        result.definitions[key]=definitions[0] if all(d is definitions[0] for d in definitions) else None
        if any(key in child.writes for child in normalized):result.writes.add(key)
    return result
