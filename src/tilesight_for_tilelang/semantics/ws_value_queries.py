"""WS-only demanded element/state rules over the shared definition inventory.

Expression evaluation belongs to ExpressionResolver. These rules only select
the relevant definitions and historical coordinates; they never replay an IR.
"""
from dataclasses import replace

from .contracts import QueryLoopSummary
from .expression_index import expression_children


def with_coordinate(overrides, identity, value):
    values = dict(overrides)
    values[identity] = value
    return tuple(sorted(values.items()))


class WSValueQueries:
    def __init__(self, resolver, t, seed, query_use, query_definition, entry, finish, leaf,
                 prepared_domain=None):
        self.resolver, self.t, self.seed = resolver, t, seed
        self.use, self.definition, self.entry = query_use, query_definition, entry
        self.finish, self.leaf = finish, leaf
        self.prepared_domain = prepared_domain
        self.limit = 4096

    def failure(self, record, expected, reason):
        return self.leaf(record.definition_id, expected, 'unresolved', 'ws_memory_' + reason)

    def incomplete_loop(self, record, expected, parts):
        # Publish a local missing value, never a partially expanded state table.
        # Provenance and the original failure/budget reasons remain inspectable.
        unknown = self.failure(record, expected, 'loop_value_unresolved')
        return self.finish(unknown.expression, (*parts, unknown))

    def expression_size(self, expression):
        """Bound tree occurrences, including repeated references to one DAG node."""
        stack, count = [expression], 0
        while stack and count <= self.limit:
            current = stack.pop()
            count += 1
            stack.extend(child for _, child in expression_children(current))
        return count

    def oversized_loop(self, record, expected, parts):
        budget = self.failure(record, expected, 'expression_budget')
        return self.incomplete_loop(record, expected, (*parts, budget))

    def direct_cell_recurrence(self, record, expected):
        """An unconditional arithmetic update of exactly the requested cell.

        This only chooses evaluation order; it supplies no recurrence formula.
        Conditional writes, aliases and cross-element recurrences keep the
        existing demand walk.
        """
        t, resolver = self.t, self.resolver
        tail = resolver.definitions.get(dict(record.alternatives).get('iteration_exit'))
        if (tail is None or tail.kind not in ('scalar','memory_write') or
                not tail.single_cell_write or tail.target_view is None or
                not tail.target_view.same_as(expected.buffer)):
            return False
        indices = [resolver.by_operand.get((tail.source, 'index:'+str(i)))
                   for i in range(len(expected.indices))]
        if any(uid is None or not isinstance(resolver.uses[uid].expression,t.IntImm) or
               not isinstance(x,t.IntImm) or int(resolver.uses[uid].expression)!=int(x)
               for uid,x in zip(indices,expected.indices)):
            return False
        use = resolver.uses[tail.value_use]
        def arithmetic(x):
            if isinstance(x,(t.IntImm,t.FloatImm,t.Var,t.BufferLoad)):
                return True
            if isinstance(x,t.Cast):
                return arithmetic(x.value)
            return isinstance(x,(t.Add,t.Sub,t.Mul)) and arithmetic(x.a) and arithmetic(x.b)
        if not isinstance(use.expression,(t.Add,t.Sub,t.Mul)) or not arithmetic(use.expression):
            return False
        for ref in use.references:
            prior = resolver.definitions.get(ref.definition_id)
            read = ref.expression
            if (prior is not None and prior.kind=='loop_body' and prior.loop_source==record.loop_source
                    and isinstance(read,t.BufferLoad) and read.buffer.same_as(expected.buffer)
                    and len(read.indices)==len(expected.indices) and all(
                        isinstance(a,t.IntImm) and isinstance(b,t.IntImm) and int(a)==int(b)
                        for a,b in zip(read.indices,expected.indices))):
                return True
        return False

    def loop(self, record, expected, overrides, extent, *, current_use=False, assumptions=(), prepared_minimum=None):
        t, resolver = self.t, self.resolver
        tree = resolver.loops.get(record.loop_source)
        if (tree is None or tree.attribute('thread_binding') is not None
                or tree.attribute('kind') not in (t.ForKind.SERIAL, t.ForKind.UNROLLED)):
            return self.failure(record, expected, 'loop_kind_unsupported')
        minimum = (self.use(resolver.by_operand[(record.loop_source, 'minimum')], overrides)
                   if prepared_minimum is None else self.finish(t.IntImm(tree.attribute('loop_var').dtype,prepared_minimum)))
        if any(v is None or v.status != 'constant' or not isinstance(v.expression, t.IntImm)
               for v in (minimum, extent)):
            return self.failure(record, expected, 'loop_bounds_unresolved')
        start, count = int(minimum.expression), int(extent.expression)
        if count < 0:
            return self.failure(record, expected, 'loop_bounds_unresolved')
        if count > self.limit:
            return self.failure(record, expected, 'expansion_budget')
        coordinate = next((d for d in resolver.index.definitions
                           if d.source == tree.source and d.kind == 'coordinate'), None)
        if coordinate is None:
            return self.failure(record, expected, 'loop_coordinate_unavailable')
        variable = resolver.symbols[coordinate.symbol_id].variable
        alternatives = dict(record.alternatives)
        # Entry precedes this loop, so its coordinate must not leak into that
        # version. Other (outer) loop coordinates remain available.
        outer = tuple((k, v) for k, v in overrides if k != coordinate.definition_id)

        def at_entry():
            target = alternatives.get('entry')
            return (self.definition(target, expected, outer) if target else
                    self.entry(expected, record.definition_id + ':entry'))

        def after(iteration):
            target = alternatives.get('iteration_exit')
            if target is None:
                return self.failure(record, expected, 'loop_tail_unavailable')
            return self.definition(target, expected,
                                   with_coordinate(outer, coordinate.definition_id, iteration))

        def finite_after(iteration):
            # Historical exits otherwise recurse through every preceding
            # iteration before any memo entry is completed. Warm those same
            # definitions in source order for a direct same-cell recurrence.
            # The resolver retains all address, outer-coordinate and thread
            # context dimensions in its existing memo keys.
            if self.direct_cell_recurrence(record, expected):
                for prior in range(start,iteration):
                    after(prior)
            return after(iteration)

        current = dict(overrides).get(coordinate.definition_id)
        if current is None and variable in self.seed.fixed_coordinates:
            current = int(self.seed.fixed_coordinates[variable])
        if prepared_minimum is not None:
            from .ws_counter_steps import summarize
            summarized = summarize(self, record, expected, outer, start, count, current,
                                   variable, coordinate.definition_id, at_entry)
            if summarized is not None:
                return self.finish(summarized.expression, (minimum, extent, summarized))
        if record.kind == 'loop_body' and current is None and current_use:
            tail = resolver.definitions.get(alternatives.get('iteration_exit'))
            # An unconditional overwrite has no recurrence to simulate. Prove
            # that the current use excludes the entry iteration, then query the
            # tail in historical mode without installing that path assumption.
            if tail is not None and tail.kind in ('scalar', 'memory_write') and tail.single_cell_write:
                from contextlib import ExitStack
                from tilelang import tvm
                analyzer = tvm.arith.Analyzer()
                analyzer.bind(variable, tvm.ir.Range.from_min_extent(start, count))
                with ExitStack() as stack:
                    for condition in assumptions:
                        if condition is not None:
                            stack.enter_context(analyzer.constraint_scope(condition))
                    has_previous = analyzer.can_prove(variable > start)
                if has_previous:
                    value = self.definition(tail.definition_id, expected, outer)
                    if value.status in ('constant', 'symbolic'):
                        expression = t.stmt_functor.substitute(value.expression, {variable:variable-1})
                        result = self.finish(expression, (minimum, extent, value))
                        summary = QueryLoopSummary(record.definition_id, tree.source,
                            'ws_previous_iteration_overwrite', None, None, None, count)
                        return replace(result, summaries=tuple(dict.fromkeys((*result.summaries,summary))))
        if record.kind == 'loop_exit':
            result = at_entry() if count == 0 else finite_after(start + count - 1)
        elif current is not None:
            if not start <= current < start + count:
                return self.failure(record, expected, 'iteration_out_of_range')
            result = at_entry() if current == start else finite_after(current - 1)
        elif count:
            # Finite body-state function. Retain k, never substitute final state
            # for an arbitrary iteration of the pipeline.
            values = [at_entry()]
            table_size = self.expression_size(values[0].expression)
            from tilelang import tvm
            analyzer = tvm.arith.Analyzer()
            base = values[0].expression
            # Control-state int32/int64 can represent every offset admitted by
            # the finite-count budget. Narrow integer tables keep Selects.
            affine = str(base.dtype) in ('int32','int64') and values[0].status in ('constant','symbolic')
            delta = None
            compact = None
            for i in range(start, start + count - 1):
                if values[-1].status == 'unresolved':
                    return self.incomplete_loop(record, expected, (minimum, extent, *values))
                if table_size > self.limit and compact is None:
                    return self.oversized_loop(record, expected, (minimum, extent, *values))
                values.append(after(i))
                # The finite table repeats state expressions and introduces a
                # Select, equality, coordinate and constant for each extra arm.
                table_size += 4 + self.expression_size(values[-1].expression)
                offset = len(values)-1
                affine &= values[-1].status in ('constant','symbolic') and values[-1].expression.dtype==base.dtype
                if affine:
                    if delta is None:
                        delta = analyzer.simplify(values[-1].expression-base)
                    affine = analyzer.can_prove(values[-1].expression ==
                        base+t.IntImm(base.dtype,offset)*delta)
                # Every stored value is verified, including the last one. No
                # sample or extrapolation beyond the finite loop is used.
                compact = (analyzer.simplify(base+t.Cast(base.dtype,variable-start)*delta)
                           if affine else None)
                if compact is not None and self.expression_size(compact)>self.limit:
                    compact = None
            if values[-1].status == 'unresolved':
                return self.incomplete_loop(record, expected, (minimum, extent, *values))
            if table_size > self.limit and compact is None:
                return self.oversized_loop(record, expected, (minimum, extent, *values))
            expression = compact if compact is not None else values[-1].expression
            if compact is None:
                for offset in range(count - 2, -1, -1):
                    expression = t.Select(variable == start + offset, values[offset].expression, expression)
            result = self.finish(expression, values)
        else:
            return self.failure(record, expected, 'empty_loop_body')
        if result.status == 'unresolved':
            return self.incomplete_loop(record, expected, (minimum, extent, result))
        if self.expression_size(result.expression) > self.limit:
            return self.oversized_loop(record, expected, (minimum, extent, result))
        result = self.finish(result.expression, (minimum, extent, result))
        final = int(result.expression) if isinstance(result.expression, t.IntImm) else None
        summary = QueryLoopSummary(record.definition_id, tree.source,
            'ws_demand_' + record.kind, None, None, final, count)
        return replace(result, summaries=tuple(dict.fromkeys((*result.summaries, summary))))
