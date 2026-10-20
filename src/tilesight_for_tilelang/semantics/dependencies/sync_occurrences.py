"""Scoped source occurrence lookup shared by synchronization consumers.

Channel-specific inverses retain source domains; this module assigns no hardware
barrier generation and creates no completion/dependency claims.
"""
from itertools import combinations
from copy import copy

from .domains import expand_preserving_evaluation
from .participants import _bounds
from .sync_ordinals import build_sync_ordinal_map
from .ordinal_arithmetic import safe_rank as _safe_rank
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
    def in_summary(self, summary):
        """Change lookup ownership without changing query coordinates/domain."""
        other = copy(self)
        other.summary = summary
        return other

    def __init__(self, index, summary, family, channel=None):
        tvm, _ = _tir()
        self.index, self.summary, self.family = index, summary, family
        self.view = build_sync_ordinal_map(index.streams, summary, family, channel=channel)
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
    def __init__(self, candidates, *, kinds=('mbarrier', 'named')):
        self.streams = candidates.streams
        self.frames = {}
        self.channels = {}
        for summary in self.streams.summaries:
            for family in summary.families:
                if family.advances and family.effect.identity.kind in kinds:
                    key = (id(summary),*_key(family.effect.identity,family.slot),family.channel)
                    self.channels.setdefault(key,[]).append(family)
                    if family.effect.identity.kind == 'named' and family.effect.kind == 'arrive_wait':
                        release_key = (id(summary),*_key(family.effect.identity,family.slot),'release')
                        self.channels.setdefault(release_key,[]).append(family)

    def frame(self, summary, family, channel=None):
        channel = family.channel if channel is None else channel
        key = (id(family), channel)
        if key not in self.frames:
            self.frames[key] = _Frame(self,summary,family,channel)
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
            source=self.frame(frame.summary,family,channel)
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
