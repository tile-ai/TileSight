"""Lazy immutable source graph. Both numerical and provenance projections use it."""
from .contracts import SourceEdge, SourceNode
from .access import match, same_actor_visible, singleton_actor
from .loops import loop_source


class Sources:
    def __init__(self, query):
        self.q, self.m = query, query.m
        self.call_operations = {s['expr_ref']: self.m.operations[oid]
                                for oid, s in self.m.source_operations.items() if s.get('expr_ref')}

    def node(self, did, read, ctx, *, region=False, purpose='sources'):
        token = (self.q.session.epoch, did, self.q.session.request(read, ctx, purpose), region)
        nodes = self.q.session.nodes
        if token not in nodes:
            generation = self.q.session.transient_generation
            node = self._node(did, read, ctx, region)
            self.q.session.note_transient(node.reason)
            # Construction-cycle/visibility failures can acquire new evidence.
            if (node.reason not in ('loop_backedge_pending', 'query_definition_budget',
                                   'recursive_definition', 'structural_value_pending', 'publication_cycle')
                    or self.q.session.reusable_pending(node.reason, generation)):
                nodes[token] = node
            return node
        return nodes[token]

    def _node(self, did, read, ctx, region):
        if not did:
            return SourceNode(None, 'input', reason='missing_definition')
        d = self.m.definitions[did]
        shared = self.m.storages.get(d.symbol_ref, {}).get('scope', '').startswith('shared')
        writer = self.q.session.writer_context(d.context_ref, ctx,
            relation='independent' if shared else 'same_instance')
        prior = SourceEdge('prior', self.m.contexts[d.context_ref].memory_env.get(d.symbol_ref))
        if d.kind == 'bind':
            return SourceNode(did, 'bind', (SourceEdge('payload', d.rhs_ref, d.context_ref, True),),
                              coverage='exact', visibility='lexical')
        if d.kind == 'store':
            matched = match(self.q, read, ctx, d.address_ref, writer,
                            independent_threads=shared) if read and not region else None
            if matched is False:
                # This write cannot define the requested element. Its actor's
                # visibility is irrelevant; checking the whole reaching graph
                # here repeats work for every unrelated element/version.
                return SourceNode(did, 'store', (prior,), coverage='disjoint')
            edges = (SourceEdge('payload', d.rhs_ref, d.context_ref, True),)
            if matched is not True:
                edges += (prior,)
            visible = same_actor_visible(self.q, self.m.storages[d.symbol_ref], writer, prior.ref, read)
            if matched is True and not visible:
                edges += (prior,)
            return SourceNode(did, 'store', edges,
                coverage='exact' if matched is True else 'unknown',
                visibility='ordered_actor' if visible else 'unproved',
                reason=None if matched is not None else 'read_element_not_matched')
        if d.kind == 'guarded_merge':
            projection_reason = None
            if read and not region:
                from .projection import project_sources
                projected = project_sources(self.q, did, read, ctx)
                if projected.kind == 'forward':
                    return projected
                if projected.reason in ('loop_backedge_pending', 'recursive_definition',
                                        'query_definition_budget', 'structural_value_pending'):
                    projection_reason = projected.reason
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
                              visibility='unproved' if cross_actor else 'lexical', reason=projection_reason)
        if d.kind in ('loop_header', 'loop_exit'):
            return loop_source(self.q, d, read, ctx, region)
        if d.kind == 'publication' and read and not region:
            if self.q.session.structural_depth:
                return SourceNode(did, 'publication', reason='structural_value_pending')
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
