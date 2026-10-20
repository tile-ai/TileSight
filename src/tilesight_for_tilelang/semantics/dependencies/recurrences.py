"""Bounded constant-step control summaries for one symbolic serial body."""

from dataclasses import replace

from ..contracts import ScalarRecurrence
from ..loops import escaped_scalars, scalar_writes
from ..structure import WS_SCOPE_ATTRIBUTE
from . import scalars
from .domains import constant, resolve
from .regions import _safe, _same, _true


def _expressions(proof, axis):
    from tilelang import tvm
    t=tvm.tirx
    offset=t.Cast('int64',axis.variable)-t.IntImm('int64',axis.start)
    value=t.IntImm('int64',int(proof.initial))+offset*t.IntImm('int64',proof.delta)
    after=value+t.IntImm('int64',proof.delta)
    return tuple(t.Cast(proof.buffer.dtype,v) if str(proof.buffer.dtype)!='int64' else v
                 for v in (value,after))


def _summary(context,buffer,value):
    """A synthesized value is not an executable expression definition."""
    context.scalar_buffers[buffer.data]=buffer
    context.loads[buffer.data]=value
    context.unknown_loads.pop(buffer.data,None)
    context.definitions[buffer.data]=None
    context.writes.add(buffer.data)


def _direct_statements(node):
    """Inventory only: cross sequencing and known execution-neutral metadata.

    All write/escape/alias checks still inspect the original complete body.
    Conditional, repeated and lexical scopes are not direct statements.
    """
    if node.kind == 'sequence':
        for _, child in node.children:
            yield from _direct_statements(child)
    elif node.kind == 'attribute' and node.attribute('attr_key') == WS_SCOPE_ATTRIBUTE:
        yield from _direct_statements(node.child('body'))
    else:
        yield node


def prepare(tree,axis,entry,body,*,opaque_scope=False):
    from tilelang import tvm
    t=tvm.tirx
    context=body.expression_context.fork()
    if opaque_scope or axis.execution not in ('temporal','serial_element') or axis.extent<=1:
        return context,()
    source=tree.child('body')
    direct=tuple(_direct_statements(source))
    direct_stores={n.source for n in direct if n.kind=='store'}
    writes=scalar_writes(source,entry.expression_context.data_buffers)
    escaped=escaped_scalars(source,entry.expression_context.scalar_buffers,entry.expression_context.vmap)
    local=set()
    def allocations(node):
        if node.kind=='block':local.update(b.data for b in node.attribute('alloc_buffers'))
        if node.kind=='declaration' and type(node.statement).__name__=='AllocBuffer':
            local.add(node.statement.buffer.data)
        for _,child in node.children:allocations(child)
    allocations(source)
    proofs=[]
    for key,sites in writes.items():
        if len(sites)!=1 or sites[0].source not in direct_stores or key in local or key in escaped:
            continue
        site=sites[0];stmt=site.statement;buffer=stmt.buffer
        original=entry.expression_context.scalar_buffers.get(key)
        if (not scalars.eligible(buffer,context) or str(buffer.dtype) not in ('int32','int64')
                or original is None or not _same(original,buffer)):
            continue
        value=stmt.value
        if isinstance(value,t.BufferLoad):
            load,amount=value,t.IntImm(buffer.dtype,0)
        elif isinstance(value,(t.Add,t.Sub)):
            load,amount=value.a,value.b
            if isinstance(value,t.Add) and isinstance(load,t.IntImm):load,amount=amount,load
        else:continue
        if not (isinstance(load,t.BufferLoad) and _same(load.buffer,buffer)
                and isinstance(amount,t.IntImm) and str(amount.dtype)==str(buffer.dtype)):
            continue
        predicates=[p for p in (getattr(stmt,'predicate',None),getattr(load,'predicate',None)) if p is not None]
        if any(constant(p,body)!=1 for p in predicates):continue
        if any(constant(i,body)!=0 for i in tuple(stmt.indices)+tuple(load.indices)):continue
        # A second view cannot share the scalar substitution just because its
        # storage variable is equal. Keep view aliasing outside this slice.
        aliases=[]
        def views(n):
            if isinstance(n,(t.BufferLoad,t.BufferStore)) and _same(n.buffer.data,key) and not _same(n.buffer,buffer):
                aliases.append(n)
        t.stmt_functor.post_order_visit(source.statement,views)
        if aliases:continue
        initial=constant(t.BufferLoad(buffer,[0]*len(buffer.shape)),entry)
        if initial is None:continue
        step=int(amount)*(-1 if isinstance(value,t.Sub) else 1)
        final=initial+axis.extent*step
        bits=int(str(buffer.dtype)[3:]);lo,hi=-(2**(bits-1)),2**(bits-1)-1
        if not (lo<=min(initial,final)<=max(initial,final)<=hi):continue
        # Every introduced intermediate is int64; check before constructing it.
        if not all(-(2**63)<=x<2**63 for x in (initial,step,axis.start,
                   axis.start+axis.extent-1,axis.extent*step)):
            continue
        proof=ScalarRecurrence(tree.source,site.source,buffer,t.IntImm(buffer.dtype,initial),step)
        before,after=_expressions(proof,axis)
        if not (_safe(before,context) and _safe(after,context)):continue
        trial=context.fork()
        _summary(trial,buffer,trial.analyzer.simplify(before))
        # Validate original source evaluation after binding the recurrence, not
        # a simplified update that could conceal finite-width arithmetic.
        updated,reason=resolve(stmt.value,replace(body,expression_context=trial))
        if reason or not _true(t.EQ(updated,after),trial):continue
        _summary(context,buffer,context.analyzer.simplify(before))
        proofs.append(proof)
    return context,tuple(proofs)


def finish(proofs,axis,body,child_exit,parent_exit):
    from tilelang import tvm
    t=tvm.tirx
    result=parent_exit.fork();gaps=[]
    for proof in proofs:
        _,expected=_expressions(proof,axis)
        actual,reason=resolve(t.BufferLoad(proof.buffer,[0]*len(proof.buffer.shape)),
                              replace(body,expression_context=child_exit))
        if reason or not _true(t.EQ(actual,expected),child_exit):
            reason=proof.loop.node_id+':recurrence_preservation_not_interpreted'
            result.invalidate_scalar(proof.buffer,reason);gaps.append(reason)
            continue
        final=int(proof.initial)+axis.extent*proof.delta
        _summary(result,proof.buffer,t.IntImm(proof.buffer.dtype,final))
    return result,tuple(dict.fromkeys(gaps))
