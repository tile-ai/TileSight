"""Position-aware, consumer-neutral queries over the immutable definition index.

Only explicit requests evaluate expressions. A stage name is attribution only.
Every request owns its memo/recursion stack, so no answer leaks between contexts,
protected coordinates or requested forms. No kernel or data computation is run.
"""

from dataclasses import dataclass, replace
from contextlib import ExitStack

from .contracts import QueryResult, QueryEntryFact
from .expression_index import expression_children, private_cell
from .views import same_coordinate_view


@dataclass(frozen=True)
class _Value:
    expression: object
    status: str = 'symbolic'
    references: tuple = ()
    definitions: tuple = ()
    reasons: tuple = ()
    summaries: tuple = ()
    entries: tuple = ()
    coordinates: tuple = ()
    attribution_reasons: tuple = ()
    value_coordinates: tuple = ()
    value_attribution_reasons: tuple = ()
    publications: tuple = ()


def _unique(items):
    return tuple(dict.fromkeys(items))


class ExpressionResolver:
    """Reuse one inventory; resolve independent queries against supplied facts."""

    def __init__(self, index):
        self.index = index
        self.uses = {u.use_id: u for u in index.uses}
        self.definitions = {d.definition_id: d for d in index.definitions}
        self.symbols = {s.symbol_id: s for s in index.symbols}
        self.by_operand = {(u.source, u.operand): u.use_id for u in index.uses}
        self.loops = {node.source: node for node in index.loops}

    def resolve(self, request, context, *, protected_coordinates=(), assumptions=(), ws_loop_domains=()):
        from tilelang import tvm
        from .operations import COLLECTIVES, _op_name, pure_value_call
        from .expressions import _safe_value
        from ..errors import Refusal
        t = tvm.tirx
        seed = context.fork()
        # Entry facts never come from the bounded-rule temporary working seed.
        entry_seed = context.fork()
        entry_facts = {}
        symbol_ids = {s.variable: s.symbol_id for s in self.index.symbols}
        coordinate_ids = {c.symbol_id for c in self.index.coordinates}
        coordinate_vars = {s.variable: s.symbol_id for s in self.index.symbols
                           if s.symbol_id in coordinate_ids}
        protected = set(protected_coordinates)
        memo, active, opaque, opaque_status = {}, set(), {}, {}
        history_depth = 0
        ws_queries = 0
        root = self.uses[request.use_id]
        ws_enabled = (request.ws_scope is not None and
                      root.source.path[:len(request.ws_scope.path)] == request.ws_scope.path)
        used_loop_domains = []

        def prepared_loop_domain(source, overrides):
            if not ws_enabled or not ws_loop_domains:
                return None
            from .ws_query_domains import select_domain
            domain = select_domain(ws_loop_domains, request.ws_scope, source,
                overrides, seed.fixed_coordinates, self.definitions, self.symbols, self.index)
            if domain is not None:
                used_loop_domains.append(domain.fact_id)
            return domain

        def is_private(buffer):
            return private_cell(buffer, allow_local=ws_enabled)

        def ws_memory(buffer):
            return ws_enabled and str(buffer.scope()) in ('shared', 'shared.dyn', 'local', 'local.var')

        def definition_kind(record):
            return ('scalar' if ws_enabled and record.kind == 'memory_write'
                    and record.single_cell_write else record.kind)
        # Validate without evaluating siblings or rebuilding definition references.
        selected = root.expression
        for component in request.child_path:
            children = dict(expression_children(selected))
            if component not in children:
                return QueryResult(request, None, 'unresolved',
                                   reasons=('query_child_path_invalid',))
            selected = children[component]

        def safe_simplification(expr):
            if isinstance(expr, (t.IntImm, t.FloatImm, t.StringImm, t.Var)):
                return True
            if isinstance(expr, t.Select):
                return all(safe_simplification(x) for x in (expr.condition, expr.true_value, expr.false_value))
            if isinstance(expr, (t.EQ, t.NE, t.LT, t.LE, t.GT, t.GE)):
                return safe_simplification(expr.a) and safe_simplification(expr.b)
            return _safe_value(expr, seed)

        def established_constraints(analyzer):
            stack = ExitStack()
            for predicate in assumptions:
                if predicate is not None and safe_simplification(predicate):
                    stack.enter_context(analyzer.constraint_scope(predicate))
            return stack

        def leaf(identity, expression, status, reason, *, external=False, data=False):
            identity = (identity, str(expression.dtype),
                        expression.buffer if isinstance(expression, t.BufferLoad) else None)
            if identity not in opaque:
                opaque[identity] = t.Var('result_' + str(len(opaque)), expression.dtype)
                opaque_status[opaque[identity]] = status
            return _Value(opaque[identity], status, reasons=(reason,),
                          attribution_reasons=() if external else (reason,),
                          value_attribution_reasons=() if external or data else (reason,))

        def compatible_content_view(buffer):
            return same_coordinate_view(seed.content_views.get(buffer.data), buffer)

        def finish(expression, parts=()):
            if seed.fixed_coordinates and isinstance(expression, t.PrimExpr):
                expression = t.stmt_functor.substitute(expression, seed.fixed_coordinates)
            refs = _unique(r for p in parts for r in p.references)
            defs = _unique(d for p in parts for d in p.definitions)
            reasons = _unique(r for p in parts for r in p.reasons)
            summaries = _unique(r for p in parts for r in p.summaries)
            entries = _unique(r for p in parts for r in p.entries)
            coordinates = list(c for p in parts for c in p.coordinates)
            attribution = list(r for p in parts for r in p.attribution_reasons)
            value_coordinates = list(c for p in parts for c in p.value_coordinates)
            value_attribution = list(r for p in parts for r in p.value_attribution_reasons)
            # Captured expressions are definition-time values. Inspect identity,
            # never recursively substitute them through the later mutable seed.
            def inspect(node):
                if isinstance(node, t.Var):
                    if node in coordinate_vars:
                        coordinates.append(coordinate_vars[node])
                        value_coordinates.append(coordinate_vars[node])
                    elif node not in opaque_status and node not in seed.input_symbols:
                        attribution.append('unattributed_symbol:' + symbol_ids.get(node, str(node)))
                        value_attribution.append('unattributed_symbol:' + symbol_ids.get(node, str(node)))
                elif isinstance(node, t.BufferLoad):
                    attribution.append('uncaptured_memory_value')
                    value_attribution.append('uncaptured_memory_value')
                elif isinstance(node, t.Call) and not pure_value_call(_op_name(node)):
                    attribution.append('uncaptured_call:' + _op_name(node))
                    value_attribution.append('uncaptured_call:' + _op_name(node))
            if isinstance(expression, t.PrimExpr):
                t.stmt_functor.post_order_visit(expression, inspect)
            unresolved = any(p.status == 'unresolved' for p in parts)
            # Retention is not numerical interpretation. An unchecked typed
            # expression stays symbolic/runtime; only proven-safe rewrites run.
            # No ranges are substituted into canonical expressions. In particular,
            # a singleton current-loop coordinate remains a coordinate.
            safe = safe_simplification(expression)
            simplified = tvm.arith.Analyzer().simplify(expression) if safe else expression
            remaining = []
            t.stmt_functor.post_order_visit(simplified,
                lambda n: remaining.append(opaque_status[n]) if isinstance(n, t.Var) and n in opaque_status else None)
            status = ('unresolved' if unresolved else 'runtime' if 'runtime' in remaining else
                      'constant' if isinstance(simplified, (t.IntImm, t.FloatImm, t.StringImm)) else 'symbolic')
            return _Value(simplified, status, refs, defs, reasons, summaries, entries,
                          _unique(coordinates), _unique(attribution),
                          _unique(value_coordinates), _unique(value_attribution),
                          _unique(r for p in parts for r in p.publications))

        def private_read_issue(expected, indices, predicate):
            if any(p.status != 'constant' or not isinstance(p.expression, t.IntImm)
                   or int(p.expression) != 0 for p in indices):
                return 'private_cell_index_unresolved'
            if predicate is not None and (predicate.status != 'constant' or not bool(predicate.expression)):
                return 'load_predicate_unresolved'
            return None

        def entry_value(expected, identity):
            """Read a missing entry alternative, never fall back past a definition."""
            if not isinstance(expected, t.BufferLoad) or not is_private(expected.buffer):
                return leaf(identity, expected, 'unresolved', 'entry_definition_unavailable')
            key = expected.buffer.data
            if key not in entry_facts:
                entry_facts[key] = QueryEntryFact(symbol_ids[key], entry_seed.scalar_buffers.get(key),
                    entry_seed.loads.get(key), entry_seed.unknown_loads.get(key, ''))
            fact = entry_facts[key]
            reason = fact.reason
            if not reason and fact.value is None:
                reason = 'private_cell_entry_unavailable'
            if not reason and (fact.view is None or not tvm.ir.structural_equal(fact.view, expected.buffer)):
                reason = 'entry_scalar_view_unavailable'
            if not reason and str(getattr(fact.value, 'dtype', '')) != str(expected.dtype):
                reason = 'entry_scalar_dtype_mismatch'
            if not reason:
                # Captured scalar expressions are already at definition time.
                # Never expand their Vars/loads against later mutable bindings.
                pending = [fact.value]
                while pending and not reason:
                    expr = pending.pop()
                    if isinstance(expr, t.BufferLoad):
                        reason = 'entry_scalar_value_not_captured'
                    elif isinstance(expr, t.Call) and not pure_value_call(_op_name(expr)):
                        reason = 'entry_scalar_value_not_captured'
                    pending.extend(child for _, child in expression_children(expr))
            result = leaf(identity, expected, 'unresolved', reason) if reason else finish(fact.value)
            return replace(result, entries=_unique((*result.entries, fact)))

        def query_use(uid, overrides=(), child_path=()):
            use = self.uses[uid]
            references = {ref.path: ref for ref in use.references}

            def walk(expr, path=()):
                if type(expr) in (int, bool):
                    return _Value(t.const(expr, 'bool' if type(expr) is bool else 'int32'), 'constant')
                if isinstance(expr, (t.IntImm, t.FloatImm, t.StringImm)):
                    return _Value(expr, 'constant')
                if isinstance(expr, t.Var):
                    ref = references[path]
                    if ref.definition_id is not None:
                        value = query_definition(ref.definition_id, expr, overrides)
                    elif expr in seed.unknown_values:
                        value = leaf(ref.reference_id, expr, 'unresolved', 'input_definition_unavailable')
                    elif expr in seed.vmap and expr not in protected:
                        bound = seed.vmap[expr]
                        value = finish(bound)
                    else:
                        value = finish(expr)
                    return replace(value, references=_unique((ref.reference_id, *value.references)))
                if isinstance(expr, t.BufferLoad):
                    ref = references[path]
                    # Resolve index/predicate only because this particular read is
                    # requested, not because every data access is in the tree.
                    indices = [walk(x, path + ('index:' + str(i),)) for i, x in enumerate(expr.indices)]
                    pred = getattr(expr, 'predicate', None)
                    predicate = walk(pred, path + ('predicate',)) if pred is not None else None
                    parts = tuple(indices) + (() if predicate is None else (predicate,))
                    if ref.definition_id is not None:
                        record = self.definitions[ref.definition_id]
                        if ws_memory(expr.buffer):
                            if any(p.status != 'constant' or not isinstance(p.expression, t.IntImm) for p in indices):
                                result = leaf(ref.reference_id, expr, 'unresolved', 'memory_read_address_unresolved')
                            elif predicate is not None and (predicate.status != 'constant' or not bool(predicate.expression)):
                                result = leaf(ref.reference_id, expr, 'unresolved', 'load_predicate_unresolved')
                            else:
                                # Freeze the use-site target. Historical iteration
                                # overrides only change writer addresses and RHSs.
                                read = t.BufferLoad(expr.buffer, [p.expression for p in indices])
                                result = memory_values.read(ref.definition_id, read, overrides, ref.reference_id)
                        elif is_private(expr.buffer) and definition_kind(record) not in ('memory_write', 'effect'):
                            issue = private_read_issue(expr, indices, predicate)
                            if issue:
                                result = leaf(ref.reference_id, expr, 'unresolved', issue)
                            else:
                                result = query_definition(ref.definition_id, expr, overrides)
                        else:
                            result = leaf(ref.reference_id, expr, 'unresolved', 'memory_version_unresolved',
                                          data=not is_private(expr.buffer))
                            result = replace(result, definitions=(ref.definition_id,))
                    elif is_private(expr.buffer):
                        issue = private_read_issue(expr, indices, predicate)
                        result = (leaf(ref.reference_id, expr, 'unresolved', issue) if issue else
                                  entry_value(expr, ref.reference_id))
                    elif expr.buffer.data in seed.contents:
                        if not compatible_content_view(expr.buffer):
                            result = leaf(ref.reference_id, expr, 'unresolved', 'supplied_input_view_unresolved')
                        elif any(p.status in ('unresolved', 'runtime') for p in parts):
                            result = leaf(ref.reference_id, expr, 'unresolved', 'supplied_input_index_unresolved')
                        elif not all(safe_simplification(p.expression) for p in parts):
                            result = leaf(ref.reference_id, expr, 'unresolved', 'supplied_input_evaluation_unchecked')
                        else:
                            read = t.BufferLoad(expr.buffer, [p.expression for p in indices],
                                predicate=None if predicate is None else predicate.expression)
                            # Reuse the existing bound/content contract without
                            # importing later mutable scalar values into the read.
                            lookup = seed.fork()
                            lookup.loads.clear()
                            lookup.unknown_loads.clear()
                            lookup.definitions.clear()
                            lookup.vmap = {v: x for v, x in lookup.vmap.items()
                                           if isinstance(x, t.IntImm) and v not in protected}
                            try:
                                # Bounds use the current path, never a sibling
                                # path or the conditions of a historical round.
                                with established_constraints(lookup.analyzer) if not overrides and not history_depth else ExitStack():
                                    value = lookup.subst(read, preserve_evaluation=True, symbolic=True)
                                loads = []
                                t.stmt_functor.post_order_visit(value,
                                    lambda n: loads.append(n) if isinstance(n, t.BufferLoad) else None)
                                result = (leaf(ref.reference_id, expr, 'unresolved', 'supplied_input_lookup_unresolved')
                                          if loads else finish(value))
                            except Refusal as error:
                                result = leaf(ref.reference_id, expr, 'unresolved', 'supplied_input_lookup:' + error.code)
                    else:
                        read = t.BufferLoad(expr.buffer, [p.expression for p in indices],
                            predicate=None if predicate is None else predicate.expression)
                        in_bounds = (all(p.status in ('constant', 'symbolic') for p in parts)
                                     and all(safe_simplification(p.expression) for p in parts)
                                     and seed._content_load_in_bounds(read))
                        result = leaf(ref.reference_id, expr, 'runtime' if in_bounds else 'unresolved',
                                      'input_content_not_supplied' if in_bounds else 'input_address_unresolved',
                                      external=in_bounds and expr.buffer.data in seed.input_buffers,
                                      data=in_bounds)
                    if not is_private(expr.buffer):
                        # Address coordinates are not the value of stored data.
                        # Keep all reference/address evidence and unknown-address
                        # reasons; predicates and resolved content retain their
                        # own value dependencies. Private cells still trace their
                        # reaching definitions (e.g. a saved loop coordinate).
                        parts = tuple(replace(p, value_coordinates=()) for p in indices) + (
                            () if predicate is None else (predicate,))
                    result = finish(result.expression, (*parts, result))
                    return replace(result, references=_unique((ref.reference_id, *result.references)))
                if isinstance(expr, t.Call):
                    name = _op_name(expr)
                    args = [walk(arg, path + ('arg:' + str(i),)) for i, arg in enumerate(expr.args)]
                    metadata = [walk(child, path + (key,)) for key, child in expression_children(expr)
                                if key.startswith('annotation')]
                    parts = (*args, *metadata)
                    if name == 'tirx.if_then_else' and len(args) == 3 and args[0].status == 'constant':
                        # Result selection is defined by this conditional intrinsic;
                        # inventory still retains both arms and their effects.
                        chosen = args[1] if bool(args[0].expression) else args[2]
                        return finish(chosen.expression, (args[0], chosen, *metadata))
                    if pure_value_call(name):
                        rebuilt = t.Call(expr.dtype, expr.op, [a.expression for a in args],
                                         annotations=getattr(expr, 'annotations', None))
                        return finish(rebuilt, parts)
                    established = name in COLLECTIVES or name in ('tl.rng_rand_float', 'tl.rng_rand_int', 'tl.rng_rand_uint')
                    status = 'runtime' if established else 'unresolved'
                    result = leaf(uid + ':' + '/'.join(path), expr, status,
                                  ('computed_value_not_available:' if established else 'call_rule_unavailable:') + name)
                    return finish(result.expression, (*parts, result))
                if isinstance(expr, t.Cast):
                    part = walk(expr.value, path + ('value',))
                    return finish(t.Cast(expr.dtype, part.expression), (part,))
                if isinstance(expr, t.Not):
                    part = walk(expr.a, path + ('value',))
                    return finish(t.Not(part.expression), (part,))
                if isinstance(expr, t.Select):
                    parts = [walk(expr.condition, path + ('condition',)),
                             walk(expr.true_value, path + ('true',)), walk(expr.false_value, path + ('false',))]
                    if parts[0].status == 'constant':
                        chosen = parts[1] if bool(parts[0].expression) else parts[2]
                        return finish(chosen.expression, (parts[0], chosen))
                    return finish(t.Select(*(p.expression for p in parts)), parts)
                if hasattr(expr, 'a') and hasattr(expr, 'b'):
                    a, b = walk(expr.a, path + ('a',)), walk(expr.b, path + ('b',))
                    return finish(type(expr)(a.expression, b.expression), (a, b))
                return leaf(uid + ':' + '/'.join(path), expr, 'unresolved', 'expression_rule_unavailable:' + type(expr).__name__)

            expression = use.expression
            for child in child_path:
                expression = dict(expression_children(expression))[child]
            return walk(expression, child_path)

        def bounded_loop(d, expected, overrides, extent):
            """Adapt existing bounded rules to one demanded state definition.

            No predecessor statement replay: entry and RHS values come from the
            shared resolver. A local range context is used only within this rule.
            """
            nonlocal seed, memo
            from .contracts import EffectiveDomain, ExecutionAxis, QueryLoopSummary, ScopedExpr
            from .dependencies import recurrences
            tree = self.loops.get(d.loop_source)
            alternatives = dict(d.alternatives)
            tail = self.definitions.get(alternatives.get('iteration_exit'))
            if (tree is None or tree.attribute('thread_binding') is not None
                    or tree.attribute('kind') not in (t.ForKind.SERIAL, t.ForKind.UNROLLED)
                    or not isinstance(expected, t.BufferLoad) or tail is None
                    or definition_kind(tail) != 'scalar' or tail.target_view is None
                    or not tvm.ir.structural_equal(tail.target_view, expected.buffer)):
                return None
            minimum = query_use(self.by_operand[(d.loop_source, 'minimum')], overrides)
            if minimum.status != 'constant' or not isinstance(minimum.expression, t.IntImm):
                return None
            start, count = int(minimum.expression), int(extent.expression)
            if count <= 1:
                return None
            target = alternatives.get('entry')
            axis = ExecutionAxis(tree.source, tree.attribute('loop_var'), start, count, 'temporal')
            axis_dtype = str(axis.variable.dtype)
            if axis_dtype not in ('int32', 'int64'):
                return None
            bits = int(axis_dtype[3:])
            if not (-(2**(bits - 1)) <= start <= start + count - 1 < 2**(bits - 1)
                    and count < 2**63):
                return None
            full_range = tvm.ir.Range.from_min_extent(t.IntImm(axis_dtype, start), t.IntImm('int64', count))
            body = seed.fork(range_overrides={axis.variable: full_range})
            if axis.variable not in body.ranges:
                body.bind_range(axis.variable, full_range)
            body.temporal_vars.add(axis.variable)
            if d.kind == 'loop_exit':
                saved_seed, saved_memo = seed, memo
                seed, memo = body, {}
                try:
                    overwritten = query_definition(tail.definition_id, expected, overrides)
                finally:
                    seed, memo = saved_seed, saved_memo
                carried = any(self.definitions[identity].kind == 'loop_body'
                    and self.definitions[identity].loop_source == d.loop_source
                    for identity in overwritten.definitions)
                if not carried and overwritten.status == 'constant' and isinstance(overwritten.expression, t.IntImm):
                    final = int(overwritten.expression)
                    summary = QueryLoopSummary(d.definition_id, tree.source, 'constant_overwrite_exit',
                                               None, final, final, count)
                    result = finish(overwritten.expression, (minimum, extent, overwritten))
                    return replace(result, summaries=_unique((*result.summaries, summary)))
            initial = query_definition(target, expected, overrides) if target else entry_value(expected, d.definition_id)
            if initial.status != 'constant' or not isinstance(initial.expression, t.IntImm):
                return None
            entry = seed.fork()
            # Only this requested scalar is hydrated. Preserve source dtype and
            # view identity; do not consult later mutable scalar tables.
            entry.loads.clear()
            entry.scalar_buffers.clear()
            entry.unknown_loads.clear()
            entry.definitions.clear()
            entry.loads[expected.buffer.data] = initial.expression
            entry.scalar_buffers[expected.buffer.data] = expected.buffer
            body = entry.fork(range_overrides={axis.variable: full_range})
            body.loads.clear()
            if axis.variable not in body.ranges:
                body.bind_range(axis.variable, full_range)
            body.temporal_vars.add(axis.variable)
            entry_domain, body_domain = EffectiveDomain(entry), EffectiveDomain(body, axes=(axis,))
            prepared, proofs = recurrences.prepare(tree, axis, entry_domain, body_domain)
            proof = next((p for p in proofs if p.update == tail.source
                          and p.buffer.same_as(expected.buffer)), None)
            # The original helper validates the update pattern. The shared
            # inventory additionally owns the reaching state at that update:
            # a pointer effect before it must not be hidden by a direct store.
            body_definition = next((record for record in self.index.definitions
                if record.kind == 'loop_body' and record.loop_source == d.loop_source
                and record.symbol_id == d.symbol_id), None)
            self_reads = tuple(ref for ref in self.uses[tail.value_use].references
                if ref.kind == 'memory' and ref.expression.buffer.data.same_as(expected.buffer.data))
            preserved_entry = (body_definition is not None and len(self_reads) == 1
                and self_reads[0].definition_id == body_definition.definition_id
                and self_reads[0].expression.buffer.same_as(expected.buffer))
            if not preserved_entry:
                return None
            state_witness = _Value(initial.expression, 'constant',
                (self_reads[0].reference_id,), (body_definition.definition_id, tail.definition_id))
            if proof is not None:
                final = int(proof.initial) + count * proof.delta
                expression = (prepared.loads[expected.buffer.data] if d.kind == 'loop_body'
                              else t.IntImm(expected.dtype, final))
                summary = QueryLoopSummary(d.definition_id, tree.source,
                    'constant_step_body' if d.kind == 'loop_body' else 'constant_step_exit',
                    int(proof.initial), proof.delta, final, count)
                result = finish(expression, (initial, minimum, extent, state_witness))
                return replace(result, definitions=_unique((*result.definitions, tail.definition_id)),
                               summaries=_unique((*result.summaries, summary)))
            if d.kind != 'loop_exit':
                return None  # min/max exits never supply generic-body state.

            captured_values = []
            def capture_rhs(site, rhs):
                nonlocal seed, memo
                uid = self.by_operand[(site.source, 'value')]
                expression = self.uses[uid].expression
                path = ('a',) if rhs.same_as(expression.a) else ('b',)
                saved_seed, saved_memo = seed, memo
                # Same recursion/identity rules; range-local memo cannot escape.
                seed, memo = body, {}
                try:
                    result = query_use(uid, overrides, path)
                finally:
                    seed, memo = saved_seed, saved_memo
                captured_values.append(result)
                return ScopedExpr(rhs, result.expression if result.status in ('constant', 'symbolic') else None,
                    site.source, status=result.status, diagnostics=result.reasons)

            summaries = recurrences.constant_extrema_exits(tree, axis, entry_domain, body_domain,
                                                          capture_rhs=capture_rhs)
            summary = next((s for s in summaries if s.store == tail.source
                            and s.buffer.same_as(expected.buffer)), None)
            if summary is None:
                return None
            result = finish(t.IntImm(expected.dtype, summary.final),
                            (initial, minimum, extent, state_witness, *captured_values))
            record = QueryLoopSummary(d.definition_id, tree.source, 'constant_' + summary.operator + '_exit',
                summary.initial, summary.rhs, summary.final, count)
            return replace(result, definitions=_unique((*result.definitions, tail.definition_id)),
                           summaries=_unique((*result.summaries, record)))

        def query_definition(did, expected, overrides):
            nonlocal history_depth, ws_queries
            d = self.definitions[did]
            historical = d.kind in ('loop_exit', 'loop_body')
            current_body_use = (ws_enabled and d.kind == 'loop_body' and history_depth == 0 and
                not overrides and len(root.source.path) > len(d.loop_source.path) and
                root.source.path[:len(d.loop_source.path)] == d.loop_source.path)
            key = (did, overrides, expected.buffer if isinstance(expected, t.BufferLoad) else None,
                   bool(history_depth or historical))
            if isinstance(expected, t.BufferLoad) and ws_memory(expected.buffer):
                key += (tuple(int(x) for x in expected.indices),)
            key += (memory_values.frame,)
            if ws_enabled and historical:
                key += (current_body_use,)
            if key in memo:
                return memo[key]
            if key in active:
                return leaf(did, expected, 'unresolved', 'cyclic_state_unresolved')
            if ws_enabled:
                ws_queries += 1
                # Bound both work and the recursive frontier before Python's
                # own recursion limit. Exhaustion belongs to this query only.
                if ws_queries > 4096 or len(active) >= 32:
                    return leaf(did, expected, 'unresolved', 'ws_memory_expansion_budget')
            active.add(key)
            history_depth += int(historical)
            alternatives = dict(d.alternatives)
            if d.kind == 'coordinate':
                replacement = dict(overrides).get(did)
                variable = self.symbols[d.symbol_id].variable
                if variable in seed.fixed_coordinates and (not ws_enabled or replacement is None):
                    replacement = int(seed.fixed_coordinates[variable])
                result = (finish(variable) if replacement is None else
                          _Value(t.IntImm(variable.dtype, replacement), 'constant'))
            elif ws_enabled and d.kind == 'shared_publish' and isinstance(expected, t.BufferLoad):
                result = memory_values.publish(d, expected, overrides)
            elif d.kind == 'memory_write' and isinstance(expected, t.BufferLoad) and ws_memory(expected.buffer):
                result = memory_values.write(d, expected, overrides)
            elif ws_enabled and memory_values.publication_unknown(d, expected):
                result = memory_values.failure(d, expected, 'thread_publication_unresolved')
            elif ws_enabled and d.kind == 'scalar' and isinstance(expected, t.BufferLoad) and any(
                    int(x) != 0 for x in expected.indices):
                result = leaf(did, expected, 'unresolved', 'private_cell_index_unresolved')
            elif definition_kind(d) == 'scalar' and (not isinstance(expected, t.BufferLoad)
                    or d.target_view is None or not tvm.ir.structural_equal(d.target_view, expected.buffer)):
                result = leaf(did + ':view:' + str(expected.dtype), expected, 'unresolved', 'scalar_view_mismatch')
            elif definition_kind(d) in ('binding', 'scalar'):
                result = query_use(d.value_use, overrides)
            elif d.kind == 'join' and self.index.scenario is not None and (
                    self.index.scenario.choice(d.source, request.occurrence) != 'preserve_domain') and not (
                    ws_enabled and (overrides or history_depth)) and memory_values.frame is None:
                arm = self.index.scenario.choice(d.source, request.occurrence)
                if arm is None:
                    result = leaf(did, expected, 'unresolved', 'selection_context_unresolved')
                else:
                    target = alternatives[arm]
                    result = (query_definition(target, expected, overrides) if target else
                              entry_value(expected, did + ':entry'))
            elif d.kind in ('conditional_store', 'join', 'block_join'):
                condition = query_use(d.condition_use, overrides)
                choice = bool(condition.expression) if condition.status == 'constant' else None
                # These predicates belong to this use, not to a summarized or
                # overridden earlier iteration. They never replace coordinates.
                if ws_enabled and choice is None and not overrides and not history_depth and condition.status == 'symbolic' and safe_simplification(condition.expression):
                    from contextlib import ExitStack
                    with ExitStack() as stack:
                        for predicate in assumptions:
                            if predicate is not None and safe_simplification(predicate):
                                stack.enter_context(seed.analyzer.constraint_scope(predicate))
                        if seed.analyzer.can_prove(condition.expression):
                            choice = True
                        elif seed.analyzer.can_prove(t.Not(condition.expression)):
                            choice = False
                if choice is not None:
                    target = alternatives['then' if choice else 'else']
                    value = (query_definition(target, expected, overrides) if target else
                             entry_value(expected, did + ':entry'))
                    result = finish(value.expression, (condition, value))
                else:
                    # Preserve alternatives; do not synthesize a live read at
                    # this later use if one incoming definition is missing.
                    values = [query_definition(target, expected, overrides) if target else
                              entry_value(expected, did + ':' + role)
                              for role, target in d.alternatives]
                    result = finish(t.Select(condition.expression, values[0].expression, values[1].expression),
                                    (condition, *values))
            elif d.kind in ('loop_exit', 'loop_body'):
                prepared_domain = prepared_loop_domain(d.loop_source, overrides)
                extent_id = self.by_operand.get((d.loop_source, 'extent'))
                if prepared_domain is not None:
                    dtype = self.loops[d.loop_source].attribute('loop_var').dtype
                    extent = _Value(t.IntImm(dtype, prepared_domain.extent), 'constant')
                else:
                    extent = query_use(extent_id, overrides) if extent_id else None
                number = int(extent.expression) if extent and extent.status == 'constant' and isinstance(extent.expression, t.IntImm) else None
                if ws_enabled and isinstance(expected, t.BufferLoad):
                    loop = self.loops.get(d.loop_source)
                    # Existing closed forms describe the generic loop body.
                    # They must not read the current-use seed while answering
                    # an explicitly instantiated historical state.
                    generic = (prepared_domain is None and not overrides and loop is not None and
                               loop.attribute('loop_var') not in seed.fixed_coordinates)
                    result = (bounded_loop(d, expected, overrides, extent)
                              if generic and number is not None and number > 1 and is_private(expected.buffer) else None)
                    if result is None:
                        result = ws_values.loop(d, expected, overrides, extent,
                            current_use=current_body_use,
                            assumptions=assumptions,
                            prepared_minimum=None if prepared_domain is None else prepared_domain.minimum)
                elif number == 0 and d.kind == 'loop_exit' or number == 1 and d.kind == 'loop_body':
                    target = alternatives.get('entry')
                    result = (query_definition(target, expected, overrides) if target else
                              entry_value(expected, did))
                    result = finish(result.expression, (extent, result))
                elif number == 1 and d.kind == 'loop_exit':
                    minimum = query_use(self.by_operand[(d.loop_source, 'minimum')], overrides)
                    coordinate = next((x for x in self.index.definitions
                                       if x.source == d.loop_source and x.kind == 'coordinate'), None)
                    target = alternatives.get('iteration_exit')
                    if minimum.status == 'constant' and isinstance(minimum.expression, t.IntImm) and target and coordinate:
                        result = query_definition(target, expected, (*overrides, (coordinate.definition_id, int(minimum.expression))))
                        result = finish(result.expression, (extent, minimum, result))
                    else:
                        result = leaf(did, expected, 'unresolved', 'loop_exit_coordinate_unresolved')
                else:
                    result = (bounded_loop(d, expected, overrides, extent)
                              if number is not None and number > 1 else None)
                    if result is None:
                        result = leaf(did, expected, 'unresolved', 'loop_state_rule_unavailable')
                    if extent:
                        result = finish(result.expression, (extent, result))
            else:
                result = leaf(did, expected, 'unresolved', 'definition_rule_unavailable:' + d.kind)
                if d.kind == 'scope_exit':
                    target = alternatives.get('entry')
                    prior = query_definition(target, expected, overrides) if target else entry_value(expected, did + ':entry')
                    # Retain entry evidence/reasons, never publish its value as
                    # an unknown scope's completed result.
                    result = finish(result.expression, (result, prior))
            if d.kind == 'loop_body':
                # Even an unsupported recurrence varies with this active loop.
                owning = tuple(c.symbol_id for c in self.index.coordinates if c.source == d.loop_source)
                result = replace(result, coordinates=_unique((*result.coordinates, *owning)))
                result = replace(result, value_coordinates=_unique((*result.value_coordinates, *owning)))
            elif d.kind == 'loop_exit':
                # Exit summaries consume this coordinate. Preserve historical
                # references/definitions, but not an inactive iteration axis.
                owning = {c.symbol_id for c in self.index.coordinates if c.source == d.loop_source}
                result = replace(result, coordinates=tuple(c for c in result.coordinates if c not in owning))
                result = replace(result, value_coordinates=tuple(c for c in result.value_coordinates if c not in owning))
            result = replace(result, definitions=_unique((did, *result.definitions)))
            active.remove(key)
            history_depth -= int(historical)
            memo[key] = result
            return result

        def thread_context(bindings, run, unfixed_coordinates=()):
            nonlocal seed
            previous = seed
            seed = seed.fork()
            for did in unfixed_coordinates:
                definition = self.definitions[did]
                variable = self.symbols[definition.symbol_id].variable
                seed.fixed_coordinates.pop(variable, None)
            for did, value in bindings:
                definition = self.definitions[did]
                variable = self.symbols[definition.symbol_id].variable
                seed.fixed_coordinates[variable] = t.IntImm(variable.dtype, value)
            try:
                return run()
            finally:
                seed = previous

        from .memory_value_queries import MemoryValueQueries
        from .ws_value_queries import WSValueQueries
        memory_values = MemoryValueQueries(self, t, query_use, query_definition, entry_value,
                                          finish, leaf, thread_context)
        ws_values = WSValueQueries(self, t, seed, query_use, query_definition, entry_value, finish, leaf,
                                  prepared_loop_domain)
        value = query_use(root.use_id, child_path=request.child_path)
        if (value.status == 'symbolic' and str(value.expression.dtype) == 'bool' and
                safe_simplification(value.expression)):
            # Prove only this requested Boolean. Do not specialize canonical
            # address/loop coordinates through a range-aware simplifier.
            with established_constraints(seed.analyzer):
                if seed.analyzer.can_prove(value.expression):
                    value = replace(value, expression=t.const(True, 'bool'), status='constant')
                elif seed.analyzer.can_prove(t.Not(value.expression)):
                    value = replace(value, expression=t.const(False, 'bool'), status='constant')
        bounds = None
        if request.requested_form == 'range' and value.status in ('constant', 'symbolic'):
            if not safe_simplification(value.expression):
                value = replace(value, status='unresolved', reasons=(*value.reasons, 'requested_range_evaluation_unchecked'))
            else:
                bound = seed.analyzer.const_int_bound(value.expression)
                lo, hi = int(bound.min_value), int(bound.max_value)
                if -(2**63 - 1) < lo <= hi < 2**63 - 1:
                    bounds = lo, hi
                else:
                    value = replace(value, status='unresolved', reasons=(*value.reasons, 'requested_range_unavailable'))
        elif request.requested_form == 'constant' and value.status == 'symbolic':
            value = replace(value, status='unresolved', reasons=(*value.reasons, 'requested_constant_unavailable'))
        elif request.requested_form not in ('symbolic', 'constant', 'range'):
            value = replace(value, status='unresolved', reasons=(*value.reasons, 'requested_form_unsupported'))
        return QueryResult(request, value.expression, value.status, value.references,
                           value.definitions, value.reasons, bounds, value.summaries, value.entries,
                           value.coordinates, not value.attribution_reasons, value.attribution_reasons,
                           value.value_coordinates, not value.value_attribution_reasons, value.value_attribution_reasons,
                           value.publications, tuple(dict.fromkeys(used_loop_domains)))
