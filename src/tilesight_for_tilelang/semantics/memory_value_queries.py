"""Demanded element and shared publication queries, enabled only for WS."""
from dataclasses import dataclass, replace
from itertools import product

from .views import same_coordinate_view
from .contracts import QueryPublication


@dataclass(frozen=True)
class PublicationContext:
    sync: str
    storage: object
    indices: tuple
    definitions: frozenset
    bindings: tuple
    mode: str = 'probe'
    read_reference: str = ''
    unfixed_coordinates: tuple = ()


class MemoryValueQueries:
    def __init__(self, resolver, t, query_use, query_definition, entry, finish, leaf, thread_context):
        self.resolver, self.t = resolver, t
        self.use, self.definition, self.entry = query_use, query_definition, entry
        self.finish, self.leaf, self.thread_context = finish, leaf, thread_context
        self.frame = None
        self.limit = 4096
        self.read_memo = {}

    def failure(self, record, expected, reason):
        value = self.leaf(record.definition_id, expected, 'unresolved', 'memory_' + reason)
        return (self.publication_fact(record, expected, value, 'unresolved', reason=reason)
                if record.kind == 'shared_publish' else value)

    def publication_fact(self, record, expected, value, rule, bindings=(), threads=0, reason='', read=None):
        fact = QueryPublication(record.definition_id, record.source, record.symbol_id,
            tuple(int(x) for x in expected.indices), rule, value.status, bindings, threads, reason,
            None if read is None else read[0], None if read is None else read[1])
        return replace(value, publications=tuple(dict.fromkeys((*value.publications, fact))))

    def authorized(self, record, expected):
        return (self.frame is not None and self.frame.mode == 'writer'
                and record.definition_id in self.frame.definitions
                and isinstance(expected, self.t.BufferLoad)
                and expected.buffer.same_as(self.frame.storage)
                and tuple(int(x) for x in expected.indices) == self.frame.indices)

    def read(self, definition_id, expected, overrides, reference_id):
        record = self.resolver.definitions[definition_id]
        if (self.frame is None or self.frame.mode != 'writer'
                or not expected.buffer.scope().startswith('shared')
                or self.authorized(record, expected)):
            return self.definition(definition_id, expected, overrides)
        # The destination's publication proves nothing about another RHS
        # element. Check that element's complete epoch, including later writes,
        # before following its original use-point version in this thread.
        sync = self.resolver.definitions[self.frame.sync].source
        peer = next((d for d in self.resolver.index.definitions
                     if d.kind == 'shared_publish' and d.source == sync
                     and d.symbol_id == record.symbol_id), None)
        if peer is None:
            return self.failure(record, expected, 'same_thread_epoch_unavailable')
        key = (self.frame, definition_id, expected.buffer,
               tuple(int(x) for x in expected.indices), overrides, reference_id)
        if key not in self.read_memo:
            self.read_memo[key] = self.publish(peer, expected, overrides,
                read=(definition_id, reference_id, self.frame.bindings))
        return self.read_memo[key]

    def in_context(self, frame, fn):
        previous, self.frame = self.frame, frame
        try:
            return self.thread_context(frame.bindings, fn, frame.unfixed_coordinates)
        finally:
            self.frame = previous

    def uses_thread(self, uid):
        """Inspect provenance even when the selected CTA context fixes a thread."""
        pending, seen = [('use', uid)], set()
        thread_symbols = {c.symbol_id for c in self.resolver.index.coordinates if c.kind == 'thread'}
        while pending:
            item = pending.pop()
            if item in seen:
                continue
            seen.add(item)
            kind, identity = item
            if kind == 'use':
                for ref in self.resolver.uses[identity].references:
                    if ref.symbol_id in thread_symbols:
                        return True
                    if ref.definition_id:
                        pending.append(('definition', ref.definition_id))
            else:
                record = self.resolver.definitions[identity]
                if record.value_use:
                    pending.append(('use', record.value_use))
                if record.condition_use:
                    pending.append(('use', record.condition_use))
                pending.extend(('definition', target) for _, target in record.alternatives if target)
        return False

    def publication_unknown(self, record, expected):
        return (isinstance(expected, self.t.BufferLoad)
                and expected.buffer.scope().startswith('shared')
                and record.condition_use is not None and self.uses_thread(record.condition_use)
                and not self.authorized(record, expected))

    def write(self, record, expected, overrides):
        if not same_coordinate_view(record.target_view, expected.buffer):
            return self.failure(record, expected, 'view_unresolved')
        ids = [self.resolver.by_operand.get((record.source, 'index:' + str(i)))
               for i in range(len(expected.indices))]
        if any(uid is None for uid in ids):
            return self.failure(record, expected, 'writer_address_unavailable')
        if expected.buffer.scope().startswith('shared') and not self.authorized(record, expected) and any(
                self.uses_thread(uid) for uid in (*ids, record.value_use)):
            return self.failure(record, expected, 'thread_publication_unresolved')
        indices = [self.use(uid, overrides) for uid in ids]
        if any(v.status != 'constant' or not isinstance(v.expression, self.t.IntImm) for v in indices):
            return self.failure(record, expected, 'writer_address_unresolved')
        if tuple(int(v.expression) for v in indices) == tuple(int(x) for x in expected.indices):
            result = self.use(record.value_use, overrides)
            if result.value_attribution_reasons and result.status == 'symbolic':
                unknown = self.failure(record, expected, 'value_unresolved')
                return self.finish(unknown.expression, (*indices, result, unknown))
            expression = result.expression
            if str(expression.dtype) != str(expected.dtype):
                expression = self.t.Cast(expected.dtype, expression)
            return self.finish(expression, (*indices, result))
        before = dict(record.alternatives).get('before')
        result = (self.definition(before, expected, overrides) if before else
                  self.entry(expected, record.definition_id + ':before'))
        return self.finish(result.expression, (*indices, result))

    def publish(self, record, expected, overrides, *, read=None):
        """Resolve one element after a full-CTA publication, not a scheduling edge."""
        t, resolver = self.t, self.resolver
        call = resolver.uses[record.value_use].expression
        if len(call.args) != 1:
            return self.failure(record, expected, 'publication_sync_kind_unsupported')
        target = dict(record.alternatives).get('before')
        # The RHS is evaluated at a historical iteration, but the writer
        # census covers the entire publication epoch. Do not narrow loops
        # inside that epoch to the read's iteration. Outer coordinates stay
        # bound; publication/allocation boundaries stop this small graph walk.
        epoch_loops, visited, pending = set(), set(), [target]
        while pending:
            identity = pending.pop()
            if identity is None or identity in visited:
                continue
            visited.add(identity)
            definition = resolver.definitions[identity]
            if definition.kind in ('shared_publish', 'allocation'):
                continue
            if definition.kind in ('loop_body', 'loop_exit'):
                epoch_loops.add(definition.loop_source)
            pending.extend(value for _, value in definition.alternatives)
        unfixed = tuple(d.definition_id for d in resolver.index.definitions
                        if d.kind == 'coordinate' and d.source in epoch_loops)
        census_overrides = tuple((key, value) for key, value in overrides if key not in unfixed)
        axes, evidence = [], []
        for coordinate in resolver.index.coordinates:
            if coordinate.kind != 'thread' or not record.source.path[:len(coordinate.source.path)] == coordinate.source.path:
                continue
            definition = next(d for d in resolver.index.definitions
                              if d.source == coordinate.source and d.kind == 'coordinate')
            values = [self.use(resolver.by_operand[(coordinate.source, field)], overrides)
                      for field in ('minimum', 'extent')]
            evidence.extend(values)
            if any(v.status != 'constant' or not isinstance(v.expression, t.IntImm) for v in values):
                return self.failure(record, expected, 'publication_thread_domain_unresolved')
            minimum, extent = (int(v.expression) for v in values)
            if extent <= 0 or extent > self.limit:
                return self.failure(record, expected, 'publication_thread_budget')
            axes.append((definition.definition_id, range(minimum, minimum + extent)))
        count = 1
        for _, domain in axes:
            count *= len(domain)
        if count > self.limit:
            return self.failure(record, expected, 'publication_thread_budget')

        # Conditions enclosing the synchronization itself constrain participation.
        sync_guards = []
        for use in resolver.index.uses:
            prefix = use.source.path
            if (use.operand not in ('condition', 'predicate') or len(prefix) >= len(record.source.path)
                    or record.source.path[:len(prefix)] != prefix or not self.uses_thread(use.use_id)):
                continue
            arm = record.source.path[len(prefix)]
            if use.operand == 'condition' and arm not in ('then', 'else'):
                return self.failure(record, expected, 'publication_participation_unresolved')
            sync_guards.append((use.use_id, arm != 'else'))

        candidates, boundaries, all_definitions = [], set(), set()
        thread_sensitive = False
        remaining = self.limit
        problem = None

        def census(did, bindings, seen):
            nonlocal remaining, problem, thread_sensitive
            pending, may_write = [did], False
            while pending and problem is None:
                identity = pending.pop()
                if identity in seen:
                    continue
                if identity is None:
                    boundaries.add(None)
                    continue
                remaining -= 1
                if remaining < 0:
                    problem = 'publication_census_budget'
                    break
                seen.add(identity)
                d = resolver.definitions[identity]
                all_definitions.add(identity)
                alternatives = dict(d.alternatives)
                if d.kind == 'shared_publish':
                    if identity == record.definition_id:
                        problem = 'publication_epoch_loop_unresolved'
                    else:
                        boundaries.add(identity)
                elif d.kind == 'allocation':
                    boundaries.add(identity)
                elif d.kind == 'memory_write':
                    ids = [resolver.by_operand.get((d.source, 'index:' + str(i)))
                           for i in range(len(expected.indices))]
                    if any(uid is None for uid in ids):
                        problem = 'writer_address_unavailable'
                        break
                    thread_sensitive |= any(self.uses_thread(uid) for uid in (*ids, d.value_use))
                    indices = [self.use(uid, bindings) for uid in ids]
                    evidence.extend(indices)
                    exact = (same_coordinate_view(d.target_view, expected.buffer) and
                             all(v.status == 'constant' and isinstance(v.expression, t.IntImm) for v in indices))
                    may_write |= (not exact or tuple(int(v.expression) for v in indices) ==
                                  tuple(int(x) for x in expected.indices))
                    # Earlier writes by another thread still count. Lexical
                    # order alone is not a cross-thread publication boundary.
                    pending.append(alternatives.get('before'))
                elif d.kind in ('join', 'conditional_store', 'block_join'):
                    condition = self.use(d.condition_use, bindings)
                    evidence.append(condition)
                    threaded = self.uses_thread(d.condition_use)
                    thread_sensitive |= threaded
                    if condition.status == 'constant' and isinstance(condition.expression, t.IntImm):
                        pending.append(alternatives['then' if bool(condition.expression) else 'else'])
                    elif threaded:
                        problem = 'publication_participants_unresolved'
                    else:
                        pending.extend((alternatives.get('then'), alternatives.get('else')))
                elif d.kind in ('loop_body', 'loop_exit'):
                    extent_id = resolver.by_operand.get((d.loop_source, 'extent'))
                    minimum_id = resolver.by_operand.get((d.loop_source, 'minimum'))
                    thread_sensitive |= any(self.uses_thread(uid) for uid in (extent_id, minimum_id) if uid)
                    extent = self.use(extent_id, bindings) if extent_id else None
                    if extent:
                        evidence.append(extent)
                    pending.append(alternatives.get('entry'))
                    if not (extent and extent.status == 'constant' and isinstance(extent.expression, t.IntImm)
                            and int(extent.expression) == 0):
                        pending.append(alternatives.get('iteration_exit'))
                else:
                    problem = 'publication_version_unresolved:' + d.kind
            return may_write

        address = tuple(int(x) for x in expected.indices)
        for point in product(*(domain for _, domain in axes)):
            bound = dict(census_overrides)
            bound.update((identity, value) for (identity, _), value in zip(axes, point))
            bindings = tuple(sorted(bound.items()))
            probe = PublicationContext(record.definition_id, expected.buffer, address,
                                       frozenset(), bindings, unfixed_coordinates=unfixed)

            def inspect():
                nonlocal problem
                for uid, polarity in sync_guards:
                    value = self.use(uid, bindings)
                    evidence.append(value)
                    if value.status != 'constant' or not isinstance(value.expression, t.IntImm) or bool(value.expression) != polarity:
                        problem = 'publication_participation_unresolved'
                        return False
                return census(target, bindings, set())

            if self.in_context(probe, inspect):
                candidates.append(bindings)
            if problem:
                break
        if problem:
            failure = self.failure(record, expected, problem)
            return self.finish(failure.expression, (failure, *evidence))
        if len(boundaries) > 1:
            return self.failure(record, expected, 'publication_epoch_unresolved')
        if read is not None:
            # Physical thread identity is independent of historical loop
            # substitutions. Unlike ordinary publication, an RHS permission
            # must never take the uniform/multiple-writer shortcut.
            physical = tuple(identity for identity, _ in axes)
            required = dict(read[2])
            if any(identity not in required for identity in physical):
                return self.failure(record, expected, 'same_thread_coordinates_unavailable')
            if any(any(dict(candidate).get(i) != required[i] for i in physical)
                   for candidate in candidates):
                return self.failure(record, expected, 'same_thread_competing_writer')
            if read[0] not in all_definitions:
                return self.failure(record, expected, 'same_thread_version_outside_epoch')
            bindings = dict(overrides)
            bindings.update((i, required[i]) for i in physical)
            bindings = tuple(sorted(bindings.items()))
            context = PublicationContext(record.definition_id, expected.buffer, address,
                frozenset(all_definitions - boundaries), bindings, 'writer', read[1])
            result = self.in_context(context, lambda: self.definition(read[0], expected, bindings))
            return self.publication_fact(record, expected, result, 'same_thread_read', bindings, count, read=read)
        if len(candidates) > 1 and thread_sensitive:
            return self.failure(record, expected, 'publication_multiple_writers')
        if not candidates:
            previous = next(iter(boundaries), None)
            result = (self.definition(previous, expected, overrides) if previous else
                      self.entry(expected, record.definition_id + ':entry'))
            rule, bindings = 'unchanged', ()
        elif not thread_sensitive:
            result = self.definition(target, expected, overrides)
            rule, bindings = 'uniform', ()
        else:
            # No other target, epoch, or unpublished shared branch inherits
            # this writer authorization. RHS reads keep their own identities.
            context = PublicationContext(record.definition_id, expected.buffer, address,
                                         frozenset(all_definitions - boundaries), candidates[0], 'writer')
            result = self.in_context(context, lambda: self.definition(target, expected, candidates[0]))
            rule, bindings = 'single_writer', candidates[0]
        result = self.finish(result.expression, (result,))
        return self.publication_fact(record, expected, result, rule, bindings, count)
