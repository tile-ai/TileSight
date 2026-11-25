"""Session lifetime and private bindings; no mutation of operation contexts."""
from dataclasses import replace
from contextlib import contextmanager
from .contracts import QueryBudget, QueryRequest


class QuerySession:
    def __init__(self, query):
        self.q = query
        self.epoch = 0
        self.sealed = False
        self.budget = QueryBudget()
        self.nodes, self.contexts, self.values = {}, {}, {}
        self.writer_views = {}
        self.structural_depth = 0
        self.context_refs = {}
        self.construction_owner = False
        self.transient_generation = 0

    def begin_construction(self):
        """The caller owns graph mutations and invalidates when headers close."""
        self.construction_owner = True

    def note_transient(self, reason):
        if reason in ('recursive_definition', 'query_expression_budget', 'query_definition_budget',
                      'publication_cycle', 'structural_value_pending', 'definition_budget',
                      'writer_coordinate_budget'):
            self.transient_generation += 1

    def reusable_pending(self, reason, generation):
        return (reason == 'loop_backedge_pending' and self.construction_owner and not self.sealed
                and generation == self.transient_generation)

    def invalidate(self, *, sealed=False):
        self.epoch += 1
        self.sealed = sealed
        if sealed:
            self.construction_owner = False
        self.nodes.clear()
        self.contexts.clear()
        self.values.clear()
        self.writer_views.clear()
        self.context_refs.clear()

    def context(self, ref):
        return self.context_refs[ref] if ref in self.context_refs else self.q.m.contexts[ref]

    def identity(self, ctx):
        from ..extraction import key
        return (ctx.context_id, ctx.revision, ctx.definition_view, ctx.definition_view_revision,
                tuple(sorted(ctx.coordinate_bindings.items())), ctx.effective_model_guards,
                tuple(key(f) for f in ctx.condition_facts), ctx.condition_origins,
                ctx.assumption_origins, ctx.interference_scopes)

    def request(self, ref, ctx, purpose='value_dependency'):
        return QueryRequest(ref, self.q.expression_contexts.get(ref, ctx.context_id),
                            ctx.context_id, tuple(sorted(ctx.coordinate_bindings.items())),
                            purpose, self.identity(ctx), bool(self.structural_depth))

    @contextmanager
    def structural(self):
        """Source projection cannot reenter publication via address/guard values."""
        self.structural_depth += 1
        try:
            yield
        finally:
            self.structural_depth -= 1

    def bound_context(self, ctx, bindings):
        bindings = dict(ctx.coordinate_bindings, **dict(bindings))
        if bindings == ctx.coordinate_bindings:
            return ctx
        token = (self.identity(ctx), tuple(sorted(bindings.items())))
        if token not in self.contexts:
            # These are query-private views, never serialized into Module.
            self.contexts[token] = replace(ctx,
                context_id=ctx.context_id + '/query:' + str(len(self.contexts)),
                coordinate_bindings=bindings)
            self.context_refs[self.contexts[token].context_id] = self.contexts[token]
        return self.contexts[token]

    def writer_context(self, context_ref, assumptions, bindings=(), *, inherit_facts=False,
                       relation='same_instance'):
        token = (context_ref, self.identity(assumptions), tuple(bindings), inherit_facts, relation)
        if token not in self.writer_views:
            self.writer_views[token] = self._writer_context(context_ref, assumptions, bindings, inherit_facts, relation)
        return self.writer_views[token]

    def _writer_context(self, context_ref, assumptions, bindings, inherit_facts, relation):
        ctx = self.q.m.contexts[context_ref]
        same_view = (ctx.definition_view, ctx.definition_view_revision) == (
            assumptions.definition_view, assumptions.definition_view_revision)
        axes = {a['axis_id']: a['kind'] for a in ctx.axes}
        common = set(axes) & {a['axis_id'] for a in assumptions.axes}
        admitted = {sid: v for sid, v in assumptions.coordinate_bindings.items()
                    if same_view and sid in axes and
                    (relation == 'same_instance' or axes[sid] not in ('physical_thread', 'logical_element'))}
        # Explicit edge bindings are established by loop/publication projection,
        # not borrowed from the reader. They may bind a historical writer lane.
        admitted.update(dict(bindings))
        ctx = self.bound_context(ctx, admitted)
        if not inherit_facts or ctx.context_id == assumptions.context_id:
            return ctx
        from ..extraction import key
        allowed = {key(v) for sid, v in self.q.m.symbol_objects.items()
                   if self.q.m.symbols.get(sid, {}).get('input') or (sid in common and
                   (relation == 'same_instance' or axes[sid] not in ('physical_thread', 'logical_element')))}
        def stable(expr):
            bad = []
            def inspect(x):
                if isinstance(x, (self.q.t.BufferLoad, self.q.t.Call)):
                    bad.append(x)
                elif isinstance(x, self.q.t.Var) and key(x) not in allowed:
                    bad.append(x)
            self.q.t.stmt_functor.post_order_visit(expr, inspect)
            return not bad
        # Raw memory guards retain their original definition identity. Only
        # stable arithmetic constraints may travel back to another context.
        guards = tuple(dict.fromkeys(ctx.effective_model_guards + tuple(
            g for g in assumptions.effective_model_guards if same_view and
            stable(self.q.m.expressions[g[0]].raw))))
        incoming = tuple(f for f in assumptions.condition_facts if same_view and stable(f))
        facts = {key(f): f for f in ctx.condition_facts + incoming}
        if guards == ctx.effective_model_guards and set(facts) == {key(f) for f in ctx.condition_facts}:
            return ctx
        token = ('assumptions', self.identity(ctx), guards, tuple(sorted(facts)), relation)
        if token not in self.contexts:
            # Guards carry occurrence/version identity. Arithmetic facts were
            # already restricted by ContextBuilder to stable coordinates/input
            # scalars. Neither changes the writer's reaching definitions.
            self.contexts[token] = replace(ctx,
                context_id=ctx.context_id + '/assumption:' + str(len(self.contexts)),
                effective_model_guards=guards, condition_facts=tuple(facts.values()),
                condition_origins=tuple(dict(ctx.condition_origins + tuple(
                    (k, origin) for k, origin in assumptions.condition_origins if k in facts)).items()),
                assumption_origins=tuple(dict.fromkeys(ctx.assumption_origins + (
                    assumptions.assumption_origins if incoming else ()))))
            self.context_refs[self.contexts[token].context_id] = self.contexts[token]
        return self.contexts[token]
