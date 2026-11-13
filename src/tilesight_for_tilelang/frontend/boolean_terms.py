"""Exact conjunctive factors, preserving disjunction and negation semantics."""


def conjuncts(module, ref, polarity=True):
    e = module.expressions[ref]
    children = dict(e.children)
    if e.opcode == 'Not':
        return conjuncts(module, children['value'], not polarity)
    if (e.opcode == 'And' and polarity) or (e.opcode == 'Or' and not polarity):
        return tuple(term for _, child in e.children for term in conjuncts(module, child, polarity))
    return ((ref, polarity),)


def context_terms(module, ctx):
    guards = ctx.effective_model_guards + ctx.local_guards
    if ctx.ws_scope:
        return guards
    return tuple(dict.fromkeys(term for ref, polarity in guards for term in conjuncts(module, ref, polarity)))
