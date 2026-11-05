"""Structural root selection and per-occurrence recording, not a value solver.

The inventory and resolver are shared with future workload/dependency consumers.
This session selects only structure controls; it never demands ordinary values
to populate a context table or to make an inventory entry appear interpreted.
"""

from .contracts import ExpressionQuery, ScopedExpr, StructureQueryLog
from .expression_index import build_query_index, query_index_report
from .expression_query import ExpressionResolver
from ..progress import fact


def _nodes(tree):
    yield tree
    for _, child in tree.children:
        yield from _nodes(child)


def structure_root_uses(tree, index):
    """Return the declared table; inactive occurrences need not be queried."""
    fields = {}
    for node in _nodes(tree):
        if node.kind == 'loop' or (node.kind == 'attribute' and node.attribute('attr_key') == 'thread_extent'):
            fields[node.source] = {'minimum', 'extent', 'binding_minimum', 'binding_extent'}
        elif node.kind == 'branch':
            fields[node.source] = {'condition'}
        elif node.kind == 'block_realize':
            fields[node.source] = {'predicate'}
    return tuple(use.use_id for use in index.uses if use.operand in fields.get(use.source, ()))


def query_reference(request):
    """Occurrence plus operand/form identifies a normalized query, not a Var."""
    occurrence = '.'.join(map(str, request.occurrence)) or 'root'
    identity = request.use_id + '@' + occurrence + '/' + request.requested_form
    if request.child_path:
        import json
        identity += '/path=' + json.dumps(request.child_path, separators=(',', ':'))
    return identity


class StructureQuerySession:
    def __init__(self, tree, *, index=None, ws_anchors=()):
        self.index = build_query_index(tree) if index is None else index
        self.ws_anchors = tuple(ws_anchors)
        self.ws_boundaries = frozenset(n.source for n in self.ws_anchors)
        self.root_uses = structure_root_uses(tree, self.index)
        self._roots = frozenset(self.root_uses)
        self._resolver = ExpressionResolver(self.index)
        self._uses = {(u.source, u.operand): u for u in self.index.uses}
        self._results = {}

    def owns_ws(self, node, snapshot, occurrence):
        """Match the recognized occurrence domain, not just duplicated syntax."""
        from dataclasses import replace
        from .contracts import ContextNode
        from .participant_domains import participant_domain
        from .ws_structure.rebinding import compatible_context
        if node.source not in self.ws_boundaries:
            return False
        current = ContextNode(node.kind, node.source, occurrence, snapshot, syntax=node)
        current = replace(current, context=replace(snapshot, participants=participant_domain(current)))
        return any(old.source == node.source and compatible_context(old, current) for old in self.ws_anchors)

    def capture(self, source, operand, context, *, occurrence=(), protected_coordinates=(), assumptions=(), ws_scope=None):
        use = self._uses[(source, operand)]
        if use.use_id not in self._roots:
            raise ValueError('not a structural query root: ' + use.use_id)
        if ws_scope is not None and ws_scope not in self.ws_boundaries:
            raise ValueError('query owner is not a recognized WS boundary')
        request = ExpressionQuery(use.use_id, 'structure', tuple(occurrence), 'symbolic', ws_scope=ws_scope)
        identity = query_reference(request)
        # A session records each source control at each normalized occurrence
        # once. A duplicate is a caller contract error, not a reusable cache.
        if identity in self._results:
            raise ValueError('duplicate structural occurrence query: ' + identity)
        protected = tuple(dict.fromkeys((*context.temporal_vars, *protected_coordinates)))
        result = self._resolver.resolve(request, context, protected_coordinates=protected, assumptions=assumptions)
        self._results[identity] = result
        # Keep the retained result in the query log; never offer a runtime or
        # unresolved placeholder as a value that partitioning may prove true.
        resolved = result.status in ('constant', 'symbolic')
        from .expression_bounds import explicit_upper_bound
        bound = explicit_upper_bound(result, identity) if operand == 'extent' else None
        return ScopedExpr(use.expression, result.value if resolved else None, source,
            protected_variables=protected, status=result.status,
            diagnostics=result.reasons if result.status == 'unresolved' else (),
            query_ref=identity, upper_bound=bound, partial_value=None if resolved else result.value)

    def finish(self):
        return StructureQueryLog(self.index, self.root_uses, tuple(self._results.values()))


def structure_query_report(log):
    """Pure report projection; no compiler interpretation or recursive query."""
    inventory = query_index_report(log.index)
    return fact(dict(policy='structure-position-query-v2', **inventory,
        root_uses=list(log.root_uses),
        results=[dict(query_ref=query_reference(r.request), use_id=r.request.use_id,
            stage=r.request.stage, occurrence=list(r.request.occurrence),
            requested_form=r.request.requested_form, status=r.status,
            child_path=list(r.request.child_path),
            ws_scope=None if r.request.ws_scope is None else r.request.ws_scope.node_id,
            value=str(r.value), dtype=str(getattr(r.value, 'dtype', '')),
            reference_ids=list(r.reference_ids), definition_ids=list(r.definition_ids),
            reasons=list(r.reasons), bounds=r.bounds,
            coordinate_ids=list(r.coordinate_ids), attribution_complete=r.attribution_complete,
            attribution_reasons=list(r.attribution_reasons),
            value_coordinate_ids=list(r.value_coordinate_ids),
            value_attribution_complete=r.value_attribution_complete,
            value_attribution_reasons=list(r.value_attribution_reasons),
            publications=[dict(definition_id=p.definition_id, source=p.source.node_id,
                storage_symbol=p.storage_symbol, indices=p.indices, rule=p.rule,
                value_status=p.value_status, writer_bindings=p.writer_bindings,
                examined_threads=p.examined_threads, reason=p.reason,
                read_definition_id=p.read_definition_id, read_reference_id=p.read_reference_id) for p in r.publications],
            entry_facts=[dict(symbol_id=e.symbol_id, view=None if e.view is None else str(e.view),
                             value=None if e.value is None else str(e.value), reason=e.reason)
                         for e in r.entry_facts],
            loop_summaries=[dict(definition_id=s.definition_id, loop_source=s.loop_source.node_id,
                kind=s.kind, initial=s.initial, operand=s.operand, final=s.final,
                iterations=s.iterations) for s in r.loop_summaries]) for r in log.results]))
