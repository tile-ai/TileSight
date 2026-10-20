"""Symbolic memory-barrier associations from source-local release/publication.

Named protocols, async completion and target projection are separate consumers.
Unknown associations remain local; this module makes no kernel-error verdict.
"""
from itertools import combinations

from ..contracts import (SyncGenerationAssignment, MemoryProgressionCertificate,
                         MemoryGenerations)
from ..context import ExpressionContext
from .domains import expand_preserving_evaluation
from .participants import _bounds
from .sequence import _gap
from .sync_ordinals import build_sync_ordinal_map, _safe_rank
from .sync_streams import lookup_sync_cursor


class _Unknown(Exception):
    pass


def _tir():
    from tilelang import tvm
    return tvm, tvm.tirx


def _int(n):
    return _tir()[1].IntImm('int64', n)


def _and(values):
    _, t = _tir()
    result = t.const(True, 'bool')
    for value in values:
        result = t.And(result, value)
    return result


def _or(values):
    _, t = _tir()
    result = t.const(False, 'bool')
    for value in values:
        result = t.Or(result, value)
    return result


def _key(identity, slot):
    return id(identity), slot


def _parity(expression, context):
    """Only safe 0/1 XOR is added to the common integer-expression vocabulary."""
    _, t = _tir()
    def visit(node):
        if isinstance(node, t.Call) and str(getattr(node.op,'name','')) in ('tirx.bitwise_xor', 'tir.bitwise_xor'):
            if len(node.args) != 2:
                raise _Unknown('memory_parity_xor_arity')
            a, b = (visit(arg) for arg in node.args)
            if not all(_safe_rank(arg, context) and context.analyzer.can_prove(
                    t.And(arg >= 0, arg <= 1)) for arg in (a, b)):
                raise _Unknown('memory_parity_xor_operands_not_binary')
            return t.Cast(node.dtype, (t.Cast('int64', a)+t.Cast('int64', b)) % 2)
        if isinstance(node, t.Cast):
            return t.Cast(node.dtype, visit(node.value))
        if isinstance(node, (t.Add,t.Sub,t.Mul,t.FloorDiv,t.FloorMod,t.Min,t.Max)):
            return type(node)(visit(node.a),visit(node.b))
        return node
    result = visit(expression)
    if not _safe_rank(result, context):
        raise _Unknown('memory_parity_arithmetic_not_interpreted')
    return result


class _Frame:
    def __init__(self, index, summary, family):
        tvm, _ = _tir()
        self.index, self.summary, self.family = index, summary, family
        self.view = build_sync_ordinal_map(index.streams, summary, family)
        if self.view.gaps:
            raise _Unknown(self.view.gaps[0])
        self.q = self.view.ordinal
        self.context = family.domain.expression_context.fork()
        lo, hi = self.view.bounds
        self.context.bind_range(self.q, tvm.ir.Range.from_min_extent(_int(lo), _int(hi-lo+1)))
        self.coordinates = {a.variable:v for a,v in self.view.coordinates}

    def expr(self, value, *, parity=False):
        _, t = _tir()
        original = self.family.domain.expression_context
        value = _int(value) if type(value) is int else value
        value, reason = expand_preserving_evaluation(value, self.family.domain)
        if reason:
            raise _Unknown('memory_source_expression:' + reason)
        if parity:
            value = _parity(value, original)
        elif not _safe_rank(value, original):
            raise _Unknown('memory_cursor_arithmetic_not_interpreted')
        value = original.analyzer.simplify(value)
        return self.context.analyzer.simplify(t.stmt_functor.substitute(value, self.coordinates))

    def cursor(self, cohort, channel):
        count, gaps = lookup_sync_cursor(self.index.streams,self.summary,self.family,
                                        cohort.identity,cohort.slot,channel)
        if gaps:
            raise _Unknown(gaps[0])
        return count.value

    def proves(self, predicate, guard=None):
        _, t = _tir()
        analyzer = self.context.analyzer
        with analyzer.constraint_scope(self.view.image):
            if guard is None:
                return bool(analyzer.can_prove(predicate))
            if analyzer.can_prove(t.Not(guard)):
                return True
            with analyzer.constraint_scope(guard):
                return bool(analyzer.can_prove(predicate))

    def parameters(self):
        return tuple(a for a in self.family.domain.axes if
                     a.execution == 'coherent_parameter' or
                     any(a is e for e in self.family.epoch_axes))

    def shared_domain(self):
        # Physical cells are independent participants, NEVER shared predicates.
        terms = [self.view.image]
        for axis in self.parameters():
            lo, hi = _bounds(self.family.domain, axis)
            terms.extend((axis.variable >= lo, axis.variable < hi))
        return _and(terms)


class _Index:
    def __init__(self, candidates):
        self.streams = candidates.streams
        self.frames = {}
        self.channels = {}
        for summary in self.streams.summaries:
            for family in summary.families:
                if family.advances and family.effect.identity.kind == 'mbarrier':
                    key = (id(summary),*_key(family.effect.identity,family.slot),family.channel)
                    self.channels.setdefault(key,[]).append(family)

    def frame(self, summary, family):
        key = id(family)
        if key not in self.frames:
            self.frames[key] = _Frame(self,summary,family)
        return self.frames[key]

    def rows(self, summary, cohort, channel):
        return self.channels.get((id(summary),*_key(cohort.identity,cohort.slot),channel),())

    def summary(self, contribution):
        return next(s for s in self.streams.summaries if s.participants is contribution.participants)

    def locate(self, frame, cohort, channel, ordinal, active=None, *, allow_absent=False):
        """Return (source frame, query ordinal, guarded membership) pieces."""
        _, t = _tir()
        active = t.const(True,'bool') if active is None else active
        pieces=[]
        for family in self.rows(frame.summary,cohort,channel):
            source=self.frame(frame.summary,family)
            if len(source.family.epoch_axes)!=len(frame.family.epoch_axes) or any(
                    a is not b for a,b in zip(source.family.epoch_axes,frame.family.epoch_axes)):
                raise _Unknown('memory_occurrence_epoch_mismatch')
            guard=t.stmt_functor.substitute(source.view.image,{source.q:ordinal})
            for axis in source.parameters():
                if not any(axis is a for a in frame.family.domain.axes):
                    raise _Unknown('memory_occurrence_parameter_not_shared')
                lo,hi=_bounds(source.family.domain,axis)
                guard=t.And(guard,t.And(axis.variable>=lo,axis.variable<hi))
            guard=t.And(active,guard)
            if not frame.proves(t.Not(guard)):
                pieces.append((source,ordinal,guard))
        # An extra observer after all publications does not invalidate their
        # progression. Only certified absence across this entire source family
        # permits omission; partial coverage and ambiguous images still fail.
        if allow_absent and not pieces:
            return ()
        if not frame.proves(_or(p[2] for p in pieces),active):
            raise _Unknown('memory_occurrence_not_covered')
        for left,right in combinations(pieces,2):
            if not frame.proves(t.Not(t.And(left[2],right[2]))):
                raise _Unknown('memory_occurrence_not_unique')
        return pieces


def _project(piece, expression, *, parity=False):
    _,t=_tir()
    source,ordinal,_=piece
    return t.stmt_functor.substitute(source.expr(expression,parity=parity),{source.q:ordinal})


def _declaration(index,cohort):
    return next(d for d in index.streams.inventory.declarations if d.identity is cohort.identity)


def _gate(index, waited, published, shift):
    """Associate all waits between successive publications, for every publisher."""
    _,t=_tir()
    phase=_declaration(index,waited).initial_phase
    if phase not in (0,1) or waited.ordinal_gaps or published.ordinal_gaps:
        raise _Unknown('memory_cohort_facts_not_interpreted')
    assignments=[]
    for contribution in published.contributions:
        summary=index.summary(contribution)
        for family in contribution.families:
            frame=index.frame(summary,family)
            if not frame.proves(t.And(waited.aligned,published.aligned)):
                raise _Unknown('memory_reciprocal_cohorts_not_count_aligned')
            last=frame.expr(frame.cursor(waited,'wait'))-1
            pieces=index.locate(frame,waited,'wait',last)
            for piece in pieces:
                anchor=_project(piece,piece[0].cursor(published,'arrival'))
                if not frame.proves(anchor==frame.q,piece[2]):
                    raise _Unknown('memory_gate_not_between_publications')
        for family in index.rows(summary,waited,'wait'):
            frame=index.frame(summary,family)
            raw_anchor=frame.cursor(published,'arrival')
            anchor=frame.expr(raw_anchor)
            publications=index.locate(frame,published,'arrival',anchor,allow_absent=True)
            if not publications:
                continue
            for piece in publications:
                after=_project(piece,piece[0].cursor(waited,'wait'))
                if not frame.proves(after>frame.q,piece[2]):
                    raise _Unknown('memory_wait_not_before_publication')
            generation=anchor+shift
            parity=frame.expr(family.effect.operands[1],parity=True)
            if not frame.proves(parity==(generation+phase)%2):
                raise _Unknown('memory_wait_parity_not_associated')
            satisfied=t.stmt_functor.substitute(waited.count_satisfied,
                                                {waited.ordinal:generation})
            allowed=t.And(generation==-1,anchor==0) if shift==-1 else t.const(False,'bool')
            if not frame.proves(t.Or(allowed,satisfied)):
                raise _Unknown('memory_wait_generation_outside_cohort')
            assignments.append(SyncGenerationAssignment(family,waited,raw_anchor+shift))
    return assignments


def _internal_progress(index,cohorts,assignments):
    """Check all intra-pair preceding waits; other protocols stay prerequisites."""
    tvm,t=_tir()
    assigned={id(a.family):a for a in assignments}
    q=t.Var('memory_generation','int64')
    context=ExpressionContext({})
    edges={}
    parameter_ranges={}
    maximum=0
    for target in cohorts:
        for contribution in target.contributions:
            summary=index.summary(contribution)
            for family in contribution.families:
                frame=index.frame(summary,family)
                maximum=max(maximum,frame.view.bounds[1])
                for axis in frame.parameters():
                    lo,hi=_bounds(family.domain,axis)
                    old=parameter_ranges.get(axis.variable,(lo,hi))
                    parameter_ranges[axis.variable]=(min(lo,old[0]),max(hi,old[1]))
                for source in cohorts:
                    cursor=frame.expr(frame.cursor(source,'wait'))
                    pieces=index.locate(frame,source,'wait',cursor-1,cursor>0)
                    for piece in pieces:
                        assignment=assigned.get(id(piece[0].family))
                        if assignment is None:
                            raise _Unknown('memory_prior_wait_not_associated')
                        generation=_project(piece,assignment.generation)
                        if not frame.proves(generation<=frame.q,piece[2]):
                            raise _Unknown('memory_prior_wait_requires_future_generation')
                        guard=_and((frame.shared_domain(),piece[2],generation==frame.q))
                        guard=t.stmt_functor.substitute(guard,{frame.q:q})
                        allowed=[q]+[a.variable for a in frame.parameters()]
                        variables=[]
                        t.stmt_functor.post_order_visit(guard,
                            lambda x:variables.append(x) if isinstance(x,t.Var) else None)
                        if any(not any(v.same_as(a) for a in allowed) for v in variables):
                            raise _Unknown('memory_graph_retains_local_coordinate')
                        edges.setdefault((_key(source.identity,source.slot),
                                          _key(target.identity,target.slot)),[]).append(guard)
    context.bind_range(q,tvm.ir.Range.from_min_extent(_int(0),_int(maximum+1)))
    for variable,(lo,hi) in parameter_ranges.items():
        context.bind_range(variable,tvm.ir.Range.from_min_extent(t.IntImm(variable.dtype,lo),_int(hi-lo)))
    for cohort in cohorts:
        key=_key(cohort.identity,cohort.slot)
        if not context.analyzer.can_prove(t.Not(_or(edges.get((key,key),())))):
            raise _Unknown('memory_initial_or_interior_self_gate')
    a,b=(_key(c.identity,c.slot) for c in cohorts)
    if not context.analyzer.can_prove(t.Not(t.And(
            _or(edges.get((a,b),())),_or(edges.get((b,a),()))))):
        raise _Unknown('memory_initial_or_interior_cyclic_gate')


def _one_shot(index,cohort):
    _,t=_tir()
    if cohort.ordinal_gaps or _declaration(index,cohort).initial_phase not in (0,1):
        return ()
    assignments=[]
    for summary in index.streams.summaries:
        for family in index.rows(summary,cohort,'wait'):
            try:
                frame=index.frame(summary,family)
                # Counts keep shared parameters; no temporal expansion.
                if not all(frame.proves(c.total==1) for c in cohort.contributions):
                    continue
                if not frame.proves(cohort.aligned):
                    continue
                parity=frame.expr(family.effect.operands[1],parity=True)
                if not frame.proves(parity==_declaration(index,cohort).initial_phase):
                    continue
                assignments.append(SyncGenerationAssignment(family,cohort,_int(0),'one_shot'))
            except _Unknown:
                continue
    return tuple(assignments)


def _consolidate(index, certificates):
    """Keep equivalent associations; never choose a conflicting first match."""
    conflicts=set()
    by_family={}
    for certificate in certificates:
        for assignment in certificate.assignments:
            previous=by_family.setdefault(id(assignment.family),assignment)
            if previous is assignment:
                continue
            summary=next(s for s in index.streams.summaries if any(
                f is assignment.family for f in s.families))
            frame=index.frame(summary,assignment.family)
            if not frame.proves(frame.expr(previous.generation)==frame.expr(assignment.generation)):
                conflicts.add(id(assignment.family))
    certificates=tuple(c for c in certificates if not any(
        id(a.family) in conflicts for a in c.assignments))
    assignments={id(a.family):a for c in certificates for a in c.assignments}
    return certificates, assignments, conflicts


def resolve_memory_generations(candidates):
    """Resolve memory associations only; no global completeness/admission flag."""
    index=_Index(candidates)
    cohorts=[c for c in candidates.cohorts if c.identity.kind=='mbarrier']
    certificates=[]
    for cohort in cohorts:
        assignments=_one_shot(index,cohort)
        if assignments:
            certificates.append(MemoryProgressionCertificate((cohort,),assignments,kind='one_shot'))
    for a,b in combinations(cohorts,2):
        if len(a.epoch_axes)!=len(b.epoch_axes) or any(x is not y for x,y in zip(a.epoch_axes,b.epoch_axes)):
            continue
        if not all(index.rows(index.summary(c),waited,'wait')
                   for waited,published in ((a,b),(b,a)) for c in published.contributions):
            continue
        for shift_a,shift_b in ((0,-1),(-1,0)):
            try:
                assignments=tuple(_gate(index,a,b,shift_a)+_gate(index,b,a,shift_b))
                _internal_progress(index,(a,b),assignments)
                participants={id(c.participants) for cohort in (a,b) for c in cohort.contributions}
                keys={_key(c.identity,c.slot) for c in (a,b)}
                external=tuple(f for s in index.streams.summaries if id(s.participants) in participants
                               for f in s.families if f.effect.kind in ('wait','arrive_wait')
                               and _key(f.effect.identity,f.slot) not in keys)
                certificates.append(MemoryProgressionCertificate((a,b),assignments,external))
            except _Unknown:
                continue
    certificates,assignments,conflicts=_consolidate(index,certificates)
    missing=tuple(f for s in index.streams.summaries for f in s.families
                  if f.effect.identity.kind=='mbarrier' and f.effect.kind=='wait'
                  and id(f) not in assignments)
    gaps=tuple(_gap(f.effect.source,'memory_generation_conflicting_candidates' if id(f) in conflicts
                    else 'memory_generation_not_associated') for f in missing)
    return MemoryGenerations(candidates,certificates,tuple(assignments.values()),missing,gaps)
