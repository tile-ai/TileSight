"""Lazy immutable source graph. Both numerical and provenance projections use it."""
from .contracts import SourceEdge, SourceNode
from .access import match, same_actor_visible, singleton_actor
from .loops import loop_source


class Sources:
    def __init__(self, query):
        self.q, self.m = query, query.m
        self.call_operations = {s['expr_ref']: self.m.operations[oid]
                                for oid, s in self.m.source_operations.items() if s.get('expr_ref')}

    def node(self, did, read, ctx, *, region=False):
        token = (self.q.session.epoch, did, read, ctx.context_id,
                 ctx.revision, ctx.definition_view_revision, region)
        nodes = self.q.session.nodes
        if token not in nodes:
            node = self._node(did, read, ctx, region)
            # Construction-cycle/visibility failures can acquire new evidence.
            if node.reason != 'loop_backedge_pending':
                nodes[token] = node
            return node
        return nodes[token]

    def _node(self, did, read, ctx, region):
        if not did:
            return SourceNode(None, 'input', reason='missing_definition')
        d = self.m.definitions[did]
        writer = self.q.session.writer_context(d.context_ref, ctx)
        prior = SourceEdge('prior', self.m.contexts[d.context_ref].memory_env.get(d.symbol_ref))
        if d.kind == 'bind':
            return SourceNode(did, 'bind', (SourceEdge('payload', d.rhs_ref, d.context_ref, True),),
                              coverage='exact', visibility='lexical')
        if d.kind == 'store':
            matched = match(self.q, read, ctx, d.address_ref, writer) if read and not region else None
            edges = () if matched is False else (SourceEdge('payload', d.rhs_ref, d.context_ref, True),)
            if matched is not True:
                edges += (prior,)
            visible = same_actor_visible(self.q, self.m.storages[d.symbol_ref], writer, prior.ref, read)
            if matched is True and not visible:
                edges += (prior,)
            return SourceNode(did, 'store', edges,
                coverage='exact' if matched is True else 'disjoint' if matched is False else 'unknown',
                visibility='ordered_actor' if visible else 'unproved',
                reason=None if matched is not None else 'read_element_not_matched')
        if d.kind == 'guarded_merge':
            storage = self.m.storages.get(d.symbol_ref, {})
            cross_actor = storage.get('scope', '').startswith('shared') and singleton_actor(
                self.q, self.m.contexts[d.context_ref]) is None
            if cross_actor and read and not region:
                # The merge's entry can cover a whole CTA even when this
                # element's writers and its reader are the same singleton
                # thread. Prove that on the entire reaching graph before
                # using the reader's branch truth; never discard a competing
                # sibling writer merely because its guard is false here.
                cross_actor = not same_actor_visible(self.q, storage, ctx, did, read)
            alternatives = []
            for guards, alternate in d.alternatives:
                # A consumer thread's branch truth cannot exclude a writer
                # executing the opposite arm on another thread.
                truths = [] if cross_actor else [self.q.truth(ref, polarity, ctx) for ref, polarity in guards]
                if False not in truths:
                    alternatives.append(SourceEdge('alternative', alternate, guards=guards))
            return SourceNode(did, 'guarded_merge', tuple(alternatives),
                              coverage='exact' if len(alternatives) == 1 else 'conditional',
                              visibility='unproved' if cross_actor else 'lexical')
        if d.kind in ('loop_header', 'loop_exit'):
            return loop_source(self.q, d, read, ctx, region)
        if d.kind == 'publication' and read and not region:
            from ..publication import publication_query
            result = publication_query(self.q).lookup(did, read, ctx)
            if 'reason' not in result:
                return SourceNode(did, 'publication', tuple(
                    SourceEdge('publication', w['rhs_ref'], w['context_ref'], True,
                               bindings=tuple(sorted(w['bindings'].items()))) for w in result['writers']),
                    coverage='exact', visibility='published', publication_ref=did)
            return SourceNode(did, 'publication', (SourceEdge('prior', d.input_refs[0]),),
                              reason=result['reason'])
        if d.kind == 'effect':
            from ..semantics import describe
            from .access import covers
            call = self.m.expressions.get(d.rhs_ref)
            operation = self.call_operations.get(d.rhs_ref)
            if operation and operation.local_guard_refs:
                return SourceNode(did, 'effect', (SourceEdge('payload', d.rhs_ref, d.context_ref, True), prior),
                                  coverage='conditional', reason='guarded_effect')
            semantic, _ = describe(call.raw) if call and call.opcode == 'Call' else ({}, {})
            if semantic.get('effects') and not semantic.get('memory_effects_unresolved'):
                children = dict(call.children)
                targets = [children['arg:' + str(p)] for p, effect in semantic['effects']
                           if effect in ('write', 'read_write') and 'arg:' + str(p) in children]
                # A point target can be skipped only when it has no region
                # extent/wrapper that could cover a different element.
                addresses = [self.q.address(t, writer) for t in targets]
                disjoint = bool(read and targets) and all(
                    a.state == 'known' and not a.value.get('extents') and not a.value.get('wrapper')
                    and match(self.q, read, ctx, t, writer) is False for t, a in zip(targets, addresses))
                if disjoint:
                    return SourceNode(did, 'forward', (prior,), coverage='disjoint')
                coverage = bool(read) and any(covers(self.q, t, read, writer, ctx) for t in targets)
                return SourceNode(did, 'effect', (SourceEdge('payload', d.rhs_ref, d.context_ref, True),)
                    + (() if coverage and not region else (prior,)),
                    coverage='exact' if coverage else 'unknown', reason='effect_value_not_static')
            return SourceNode(did, 'effect', (prior,), reason='unknown_write_effect')
        if d.kind == 'publication':
            return SourceNode(did, 'forward', (SourceEdge('prior', d.input_refs[0]),))
        return SourceNode(did, d.kind, reason='memory_version_' + d.kind)
