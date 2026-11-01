"""Prepared TMA election facts; no device compilation or dependency solving."""
from ...participant_domains import integer


DESCRIPTOR_ARRIVAL_RULES = frozenset({
    'descriptor_bulk_noncontiguous_global', 'descriptor_bulk_shared_layout_not_linear',
})


def prepare_tma_facts(op, compiler_layout_facts=()):
    if op.site.name != 'tl.tileop.tma_copy':
        return (), ''
    if not any(a.mode=='write' and a.buffer.scope() in ('shared','shared.dyn') for a in op.site.accesses):
        return (), 'nonstandard_tma_direction'
    from tilelang import tvm
    p = op.participants
    if (p is None or not p.exact_membership or not p.frame or
            p.frame[0] != 'threadIdx.x' or any(b != (0, 1) for b in p.box.bounds[1:])):
        return (), 'election_domain_unresolved'
    lo, hi = p.box.bounds[0]
    annotations = dict(getattr(op.site.expression, 'annotations', {}) or {})
    if any('gather' in str(k) or 'scatter' in str(k) or
           (str(k)=='cluster_mask' and integer(v)!=0) for k,v in annotations.items()):
        return (), 'nonstandard_tma_variant'
    if 'leader_scope_threads' not in annotations:
        t = tvm.tirx
        axes = getattr(getattr(op.context, 'context', None), 'axes', ())
        threads = {a.variable for a in axes if getattr(a,'physical_tag',None) == 'threadIdx.x'}
        def interval_condition(expr, positive=True):
            expr=tvm.arith.Analyzer().simplify(expr)
            if isinstance(expr,t.IntImm):
                return True
            if isinstance(expr,t.Not):
                return interval_condition(expr.a, not positive)
            if isinstance(expr,t.And):
                return positive and interval_condition(expr.a) and interval_condition(expr.b)
            if isinstance(expr,(t.LT,t.LE,t.GT,t.GE,t.EQ)):
                if isinstance(expr,t.EQ) and not positive:
                    return False
                return ((isinstance(expr.a,t.Var) and expr.a in threads and integer(expr.b) is not None) or
                        (isinstance(expr.b,t.Var) and expr.b in threads and integer(expr.a) is not None))
            return False
        # P1 may specialize a serial/CTA coordinate before narrowing membership.
        # That envelope is not the lowering pass's unspecialized thread scope.
        for expression, polarity, _, _ in op.predicates:
            variables = set()
            if isinstance(expression,tvm.tirx.PrimExpr):
                tvm.tirx.stmt_functor.post_order_visit(expression,
                    lambda x:variables.add(x) if isinstance(x,tvm.tirx.Var) else None)
            if variables & threads and variables - threads:
                return (), 'election_scope_requires_unspecialized_context'
            if variables & threads and not interval_condition(expression, polarity):
                return (), 'election_scope_requires_unspecialized_context'
    scope = integer(annotations.get('leader_scope_threads', hi-lo))
    if scope is None or scope <= 0 or scope % 32 or lo % 32 or hi % 32:
        return (), 'election_scope_unresolved'
    # tl_shuffle_elect<N>: canonical physical warp id modulo ceil(N/32).
    warps = tuple(w for w in range(lo//32, hi//32) if w % (scope//32) == 0)
    election = (scope, warps)
    analyzer = tvm.arith.Analyzer()
    # A noncontiguous global rectangle excludes CheckBulkCopy1D regardless
    # of the later shared layout. Continuous regions need additional facts.
    for access in op.site.accesses:
        if access.mode != 'read' or access.buffer.scope() != 'global':
            continue
        nonfull = False
        for size, offset, shape in reversed(tuple(zip(access.extents, access.offsets, access.buffer.shape))):
            if nonfull and analyzer.can_prove(size > 1):
                return election, 'descriptor_bulk_noncontiguous_global'
            if analyzer.can_prove(tvm.tirx.Or(size != shape, offset != 0)):
                nonfull = True
    # Mirror CheckBulkCopy1D's StructuralEqual(existing, MakeLinearLayout).
    # The two layouts may describe physically contiguous addresses and still
    # differ structurally; this is the compiler's selection rule, not a claim
    # about physical contiguity. Never infer a layout from its absence.
    from tilelang.layout import make_linear_layout
    for access in op.site.accesses:
        if access.mode != 'write' or access.buffer.scope() not in ('shared', 'shared.dyn'):
            continue
        layouts = []
        for fact in compiler_layout_facts:
            if access.buffer.same_as(fact.buffer) and not any(tvm.ir.structural_equal(fact.layout, x) for x in layouts):
                layouts.append(fact.layout)
        if len(layouts) > 1:
            return election, 'shared_layout_facts_conflict'
        if len(layouts) == 1 and not tvm.ir.structural_equal(layouts[0], make_linear_layout(access.buffer)):
            return election, 'descriptor_bulk_shared_layout_not_linear'
    return election, 'bulk_variant_unresolved'
