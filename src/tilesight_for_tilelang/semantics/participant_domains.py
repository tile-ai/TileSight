"""Physical participation facts projected from captured contextual products.

Identity binding is distinct from exact membership. P1 may specialize captured
predicates with actual expansion coordinates; P2 consumes the resulting facts.
"""
from dataclasses import dataclass, replace

from .dependency_pass.geometry import Box
from .scoped_context import restore_expressions, snapshot_expressions


def integer(value):
    return value if type(value) in (int, bool) else int(value) if type(value).__name__ == 'IntImm' else None


@dataclass(frozen=True)
class ParticipantDomain:
    frame: tuple
    box: Box | None
    definite: bool
    full_cta: bool
    source_definite: bool = True
    reliable: bool = True
    reasons: tuple = ()
    conditions: tuple = ()
    empty: bool = False
    membership_definite: bool | None = None
    membership_full_cta: bool | None = None
    workload_count_estimate: int | None = None
    workload_count_assumptions: tuple = ()

    @property
    def exact_membership(self):
        return bool(self.reliable and self.box is not None and
                    (self.definite if self.membership_definite is None else self.membership_definite))

    @property
    def all_threads(self):
        return bool(self.exact_membership and
                    (self.full_cta if self.membership_full_cta is None else self.membership_full_cta))

    @property
    def precision(self):
        return ('unavailable' if not self.reliable or self.box is None else
                'exact' if self.definite else 'exact_if_executed' if self.exact_membership else 'possible_envelope')


def participant_domain(node):
    cached = node.context.participants
    if cached is not None:
        if node.status == 'unknown_context':
            return replace(cached, reliable=False, definite=False, full_cta=False,
                           reasons=tuple(dict.fromkeys((*cached.reasons, 'participant_context_unavailable'))))
        return cached
    axes = sorted((a for a in node.context.axes if a.execution == 'thread'), key=lambda a: a.physical_tag or '')
    reliable = node.status != 'unknown_context'
    conditions = tuple(str(p.value if p.value is not None else p.original) for p in node.context.predicates)
    reasons = list(node.context.participation_reasons)
    if not reliable:
        reasons.append('participant_context_unavailable')
    if not axes:
        return ParticipantDomain(('implicit_issuer',), Box(((0, 1),)),
            reliable and not node.context.predicates, False, reliable=reliable,
            reasons=tuple(dict.fromkeys(reasons + (['participant_predicate_unresolved'] if conditions else []))),
            conditions=conditions, empty=node.context.empty)
    context = restore_expressions(node.context.expressions)
    tables = dict(node.context.expressions.tables)
    ranges, values = dict(tables.get('ranges', ())), dict(tables.get('vmap', ()))
    bounds, full = [], True
    frame = tuple(a.physical_tag or a.source.node_id for a in axes)
    for axis in axes:
        chosen, bound = integer(values.get(axis.variable)), ranges.get(axis.variable)
        lo = chosen if chosen is not None else integer(bound.min) if bound is not None else axis.numeric_minimum
        extent = 1 if chosen is not None else integer(bound.extent) if bound is not None else axis.numeric_extent
        if lo is None or extent is None or extent < 0:
            return ParticipantDomain(frame, None, False, False, reliable=False,
                reasons=tuple(dict.fromkeys((*reasons, 'participant_thread_range_unresolved'))), conditions=conditions)
        bounds.append((lo, lo + extent))
        full &= lo == axis.numeric_minimum and extent == axis.numeric_extent
    definite = reliable and not node.context.empty
    for predicate in node.context.predicates:
        value = predicate.value
        definite &= value is not None and (integer(value) == 1 or
            type(value) not in (int, bool) and context.analyzer.can_prove(value))
    # Physical membership is controlled only by predicates containing a thread
    # axis.  Logical-element and value predicates still affect ``definite``
    # execution, but must not turn an all-thread operation into an inexact
    # participant envelope (for example AvgPool boundary checks).
    from .participation_predicates import thread_terms
    spatial = thread_terms((p.value for p in node.context.predicates), node.context.axes)
    proven = lambda value: value is not None and (integer(value) == 1 or
        type(value) not in (int, bool) and context.analyzer.can_prove(value))
    membership = reliable and all(proven(p) for p in spatial)
    if not membership and not node.context.empty:
        reasons.append('participant_predicate_unresolved')
    estimate, assumptions = None, ()
    if reliable and not membership and not node.context.empty:
        from .participant_counts import equality_count
        estimate, assumptions = equality_count(node.context.predicates, axes, bounds, context)
    return ParticipantDomain(frame, Box(tuple(bounds)), bool(definite), bool(full and definite),
        reliable=reliable, reasons=() if membership else tuple(dict.fromkeys(reasons)),
        conditions=conditions, empty=node.context.empty,
        membership_definite=bool(membership),
        membership_full_cta=bool(full and membership),
        workload_count_estimate=estimate, workload_count_assumptions=assumptions)


def specialize_participants(node, bindings):
    """P1-only specialization; no new instances and no primary-axis substitution."""
    from tilelang import tvm
    from .contracts import EffectiveDomain, ExecutionAxis
    from .dependencies.domains import partition
    from .participation_predicates import thread_terms
    t = tvm.tirx
    original = participant_domain(node)
    membership_fields = lambda exact, full: dict(
        membership_definite=exact, membership_full_cta=full)
    actual = {b.variable: t.IntImm(str(b.variable.dtype), b.actual_value)
              for b in bindings if b.actual_value is not None}
    if not actual or not original.reliable or original.empty or not node.context.predicates:
        return original
    if len(node.context.predicates) > 32:
        return replace(original, reasons=(*original.reasons, 'participant_specialization_budget_exceeded'))
    context = restore_expressions(node.context.expressions)
    for var, value in actual.items():
        context.bind_value(var, value)
    axes = tuple(ExecutionAxis(a.source, a.variable, a.numeric_minimum, a.numeric_extent,
                              a.execution, a.physical_tag) for a in node.context.axes
                 if a.numeric_minimum is not None and a.numeric_extent is not None)
    domain = EffectiveDomain(context, axes=axes)
    predicates = []
    for predicate in node.context.predicates:
        if predicate.value is None:
            return original
        value = predicate.value
        if isinstance(value, t.PrimExpr):
            value = t.stmt_functor.substitute(value, actual)
            value = context.analyzer.simplify(value)
        # A predicate that becomes false after binding this concrete loop
        # instance means that the occurrence does not execute.  This is an
        # activation fact, not an estimate of its physical participant subset,
        # and therefore applies to ordinary and WS paths alike.
        if integer(value) == 0:
            bounds = original.box.bounds
            return replace(original, box=Box(((bounds[0][0], bounds[0][0]), *bounds[1:])),
                           definite=True, full_cta=False, empty=True, reasons=(),
                           membership_definite=True, membership_full_cta=False)
        predicates.append(replace(predicate, value=value))
        terms = thread_terms((value,), node.context.axes)
        if not terms:
            continue
        value = terms[0]
        for term in terms[1:]:
            value = t.And(value, term)
        result = partition(domain, value)
        if not result.complete:
            return replace(original, **membership_fields(False, False), reasons=tuple(dict.fromkeys((*original.reasons,
                *(r for d in result.unresolved for r in d.gaps)))))
        if not result.domains:
            bounds = original.box.bounds
            empty_box = Box(((bounds[0][0], bounds[0][0]), *bounds[1:]))
            return replace(original, box=empty_box, definite=True, full_cta=False, empty=True, reasons=(),
                           **membership_fields(True, False))
        if len(result.domains) != 1:
            return replace(original, definite=False, full_cta=False, **membership_fields(False, False),
                           reasons=(*original.reasons, 'instance_participant_union_not_projected'))
        domain = result.domains[0]
    context = replace(node.context, expressions=snapshot_expressions(domain.expression_context),
                      predicates=tuple(predicates), participation_reasons=(), participants=None)
    return participant_domain(replace(node, context=context))


def capture_participants(root):
    """Record immutable facts once while assembling the contextual product."""
    children = tuple((role, capture_participants(child)) for role, child in root.children)
    return replace(root, children=children,
                   context=replace(root.context, participants=participant_domain(root)))


def participant_report(domain):
    from ..progress import fact
    return dict(fact(domain), precision=domain.precision,
                membership_precision='exact' if domain.exact_membership else 'unresolved',
                membership_basis=('conditional_on_execution; see_owning_structure_predicates'
                                  if domain.membership_definite is not None else 'full_execution_predicate'))
