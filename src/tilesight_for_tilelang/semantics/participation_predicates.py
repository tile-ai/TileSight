"""Separate conditional membership from occurrence activation.

Only conjunctions separate safely. A mixed disjunction/atom remains intact.
Unknown predicates remain unknown; source spelling is not a provenance proof.
"""


def thread_terms(predicates, axes):
    from tilelang import tvm
    t = tvm.tirx
    variables = {a.variable for a in axes if a.execution == 'thread'}
    result = []

    def visit(value):
        if value is None:
            result.append(None)
        elif isinstance(value, t.And):
            visit(value.a)
            visit(value.b)
        elif isinstance(value, t.PrimExpr):
            found = []
            t.stmt_functor.post_order_visit(value,
                lambda n: found.append(n) if isinstance(n, t.Var) and n in variables else None)
            if found:
                result.append(value)

    for p in predicates:
        visit(p)
    return tuple(result)
