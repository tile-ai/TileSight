"""Session lifetime and private bindings; no mutation of operation contexts."""
from dataclasses import replace
from .contracts import QueryBudget, QueryRequest


class QuerySession:
    def __init__(self, query):
        self.q = query
        self.epoch = 0
        self.sealed = False
        self.budget = QueryBudget()
        self.nodes, self.contexts, self.values = {}, {}, {}
        self.writer_views = {}

    def invalidate(self, *, sealed=False):
        self.epoch += 1
        self.sealed = sealed
        self.nodes.clear()
        self.contexts.clear()
        self.values.clear()
        self.writer_views.clear()

    def request(self, ref, ctx):
        return QueryRequest(ref, self.q.expression_contexts.get(ref, ctx.context_id),
                            ctx.context_id, tuple(sorted(ctx.coordinate_bindings.items())))

    def bound_context(self, ctx, bindings):
        bindings = dict(ctx.coordinate_bindings, **dict(bindings))
        if bindings == ctx.coordinate_bindings:
            return ctx
        token = (ctx.context_id, tuple(sorted(bindings.items())))
        if token not in self.contexts:
            # These are query-private views, never serialized into Module.
            self.contexts[token] = replace(ctx,
                context_id=ctx.context_id + '/query:' + repr(token[1]),
                coordinate_bindings=bindings)
        return self.contexts[token]

    def writer_context(self, context_ref, assumptions, bindings=(), *, inherit_facts=False):
        token = (context_ref, assumptions.context_id, tuple(bindings), inherit_facts)
        if token not in self.writer_views:
            self.writer_views[token] = self._writer_context(context_ref, assumptions, bindings, inherit_facts)
        return self.writer_views[token]

    def _writer_context(self, context_ref, assumptions, bindings, inherit_facts):
        ctx = self.q.m.contexts[context_ref]
        ctx = self.bound_context(ctx, dict(assumptions.coordinate_bindings, **dict(bindings)))
        if not inherit_facts or ctx.context_id == assumptions.context_id:
            return ctx
        from ..extraction import key
        guards = tuple(dict.fromkeys(ctx.effective_model_guards + assumptions.effective_model_guards))
        facts = {key(f): f for f in ctx.condition_facts + assumptions.condition_facts}
        if guards == ctx.effective_model_guards and set(facts) == {key(f) for f in ctx.condition_facts}:
            return ctx
        token = ('assumptions', ctx.context_id, guards, tuple(sorted(facts)))
        if token not in self.contexts:
            # Guards carry occurrence/version identity. Arithmetic facts were
            # already restricted by ContextBuilder to stable coordinates/input
            # scalars. Neither changes the writer's reaching definitions.
            self.contexts[token] = replace(ctx,
                context_id=ctx.context_id + '/assumption:' + str(len(self.contexts)),
                effective_model_guards=guards, condition_facts=tuple(facts.values()))
        return self.contexts[token]
