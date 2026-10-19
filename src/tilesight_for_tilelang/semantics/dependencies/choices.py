"""One recursive transfer interpreter over exact, coherent execution cases."""

from dataclasses import replace

from ..contracts import (ConditionalTransfer, InterpretationGap, SequenceState,
                         SequenceTransfer, TransferCase)
from .domains import box_key, covers, domain_gaps, intersect
from .loops import close_loop
from .participation import refine_node
from .regions import _integer, _same
from .sequence import _gap, _operation, compose


def _identity():
    return SequenceTransfer(SequenceState())


def _failure(node, domain, reason, *, details=()):
    gap = _gap(node.source,reason)
    summary = SequenceTransfer(SequenceState(unknown_effects=True),gaps=details+(gap,))
    return ConditionalTransfer(domain,(TransferCase(domain,summary),))


def _finish(node, domain, cases):
    cases = tuple(cases)
    if not covers(tuple(c.domain for c in cases),domain):
        return ConditionalTransfer(domain,cases,(_gap(node.source,'case_cover_not_exact'),))
    return ConditionalTransfer(domain,cases)


def _diagnostics(result):
    return result.gaps + tuple(gap for case in result.cases for gap in case.transfer.gaps)


def _coherent(domain, participants=None):
    from tilelang import tvm
    t = tvm.tirx
    allowed_kinds = ('temporal','coherent_parameter') + (('thread',) if participants is not None else ())
    if any(a.execution not in allowed_kinds for a in domain.axes):
        return False
    allowed = tuple(a.variable for a in domain.axes)
    for predicate in domain.predicates:
        variables=[]
        t.stmt_functor.post_order_visit(predicate,
            lambda x:variables.append(x) if isinstance(x,t.Var) else None)
        if any(not any(_same(v,a) for a in allowed) for v in variables):
            return False
    return True


def _loop(node, domain, participants=None):
    bodies=tuple(child for role,child in node.children if role=='body')
    if len(bodies)!=1:
        return _failure(node,domain,'loop_body_not_identified')
    body=bodies[0]
    axes=tuple(a for a in body.domain.axes if a.source==node.source and a.execution=='temporal')
    if len(axes)!=1:
        return _failure(node,domain,'temporal_axis_not_identified')
    axis=axes[0]
    if axis.extent==0:
        return ConditionalTransfer(domain,(TransferCase(domain,_identity()),))
    result=_visit(body,domain,participants)
    if result.gaps:
        return _failure(node,domain,'loop_case_cover_not_exact',details=_diagnostics(result))
    expected=box_key(domain)
    intervals=[]
    for case in result.cases:
        if domain_gaps(case.domain) or box_key(case.domain,exclude=axis.variable)!=expected:
            return _failure(node,domain,'loop_external_case_partition_not_closed',details=_diagnostics(result))
        bounds=case.domain.expression_context.ranges[axis.variable]
        start,count=_integer(bounds.min),_integer(bounds.extent)
        if start is None or count is None:
            return _failure(node,domain,'loop_case_interval_not_constant',details=_diagnostics(result))
        intervals.append((start,start+count,case))
    intervals.sort(key=lambda item:item[0])
    cursor=axis.start
    for start,end,_ in intervals:
        if start!=cursor or end<=start:
            return _failure(node,domain,'loop_case_intervals_not_exact_cover',details=_diagnostics(result))
        cursor=end
    if cursor!=axis.start+axis.extent:
        return _failure(node,domain,'loop_case_intervals_not_exact_cover',details=_diagnostics(result))
    combined=_identity()
    for start,end,case in intervals:
        closed=close_loop(case.transfer,axis,case.domain.expression_context,
                          active_interval=(start,end))
        combined=compose(combined,closed,domain.expression_context,source=node.source)
    return ConditionalTransfer(domain,(TransferCase(domain,combined),))


def _visit(node, incoming, participants=None):
    domain=intersect(node.domain,incoming)
    if participants is not None:
        domain=participants.select(domain)
    if domain.empty:
        return ConditionalTransfer(domain)
    reasons=tuple(dict.fromkeys(node.gaps + domain_gaps(domain)))
    if participants is not None:
        reasons=participants.reasons(node,reasons)
    if reasons:
        return _failure(node,domain,'execution_context_transfer_not_interpreted',
                        details=tuple(_gap(node.source,reason) for reason in reasons))
    if not _coherent(domain,participants):
        return _failure(node,domain,'execution_participation_not_interpreted')
    if node.products:
        operation = (_operation(refine_node(node,domain)) if participants is None
                     else participants.operation(node,domain))
        return ConditionalTransfer(domain,(TransferCase(domain,operation),))
    if participants is not None and node.kind in ('block','block_realize','attribute','loop'):
        physical = (node.kind=='loop' and node.syntax is not None and
                    node.syntax.attribute('thread_binding') is not None)
        wrapper = node.kind in ('block','block_realize','attribute') or physical
        if wrapper:
            if len(node.children)!=1:
                return _failure(node,domain,'scope_body_not_identified')
            result=_visit(node.children[0][1],domain,participants)
            result=participants.export(node,result,domain)
            finished=_finish(node,domain,result.cases)
            return replace(finished,gaps=finished.gaps+result.gaps)
    if node.kind=='loop':
        return _loop(node,domain,participants)
    if node.kind=='branch':
        if {role for role,_ in node.children}!={'then','else'}:
            return _failure(node,domain,'choice_arms_not_identified')
        cases=[]
        gaps=[]
        for _,child in node.children:
            result=_visit(child,domain,participants)
            cases.extend(result.cases)
            gaps.extend(result.gaps)
        result=_finish(node,domain,cases)
        return replace(result,gaps=result.gaps+tuple(gaps))
    if node.kind in ('sequence','binding','selector'):
        cases=(TransferCase(domain,_identity()),)
        for _,child in node.children:
            next_cases=[]
            for previous in cases:
                following=_visit(child,previous.domain,participants)
                if following.gaps:
                    return _failure(node,domain,'child_case_cover_not_exact',details=_diagnostics(following))
                for current in following.cases:
                    merged=compose(previous.transfer,current.transfer,
                                   current.domain.expression_context,source=node.source)
                    next_cases.append(TransferCase(current.domain,merged))
            cases=tuple(next_cases)
        return _finish(node,domain,cases)
    if node.kind=='identity':
        return ConditionalTransfer(domain,(TransferCase(domain,_identity()),))
    return _failure(node,domain,'structure_transfer_not_interpreted:'+node.kind)


def summarize_cases(node, *, domain=None, _participants=None):
    """Source-complete alternatives need an explicit target execution selection."""
    return _visit(node,domain or node.domain,_participants)


def selected_summary(node):
    """Fixed legacy return type. Never pass multiple cases as one execution."""
    result=summarize_cases(node)
    if result.domain.empty and not result.cases:
        return _identity()
    if not result.gaps and len(result.cases)==1 and covers((result.cases[0].domain,),result.domain):
        return result.cases[0].transfer
    details=result.gaps+tuple(g for c in result.cases for g in c.transfer.gaps)
    gap=InterpretationGap(node.source.node_id+':conditional-selection',
        'target_representation','conditional_selection','multiple_or_unresolved_cases_require_selection',
        (node.source,))
    return SequenceTransfer(SequenceState(unknown_effects=not result.complete),gaps=details+(gap,))
