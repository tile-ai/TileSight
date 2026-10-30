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
    def __init__(self, resolver, t, seed, query_use, query_definition, entry, finish, leaf):
        self.resolver, self.t, self.seed = resolver, t, seed
        self.use, self.definition, self.entry = query_use, query_definition, entry
        self.finish, self.leaf = finish, leaf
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

    def loop(self, record, expected, overrides, extent):
        t, resolver = self.t, self.resolver
        tree = resolver.loops.get(record.loop_source)
        if (tree is None or tree.attribute('thread_binding') is not None
                or tree.attribute('kind') not in (t.ForKind.SERIAL, t.ForKind.UNROLLED)):
            return self.failure(record, expected, 'loop_kind_unsupported')
        minimum = self.use(resolver.by_operand[(record.loop_source, 'minimum')], overrides)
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

        current = dict(overrides).get(coordinate.definition_id)
        if current is None and variable in self.seed.fixed_coordinates:
            current = int(self.seed.fixed_coordinates[variable])
        if record.kind == 'loop_exit':
            result = at_entry() if count == 0 else after(start + count - 1)
        elif current is not None:
            if not start <= current < start + count:
                return self.failure(record, expected, 'iteration_out_of_range')
            result = at_entry() if current == start else after(current - 1)
        elif count:
            # Finite body-state function. Retain k, never substitute final state
            # for an arbitrary iteration of the pipeline.
            values = [at_entry()]
            table_size = self.expression_size(values[0].expression)
            for i in range(start, start + count - 1):
                if values[-1].status == 'unresolved':
                    return self.incomplete_loop(record, expected, (minimum, extent, *values))
                if table_size > self.limit:
                    return self.oversized_loop(record, expected, (minimum, extent, *values))
                values.append(after(i))
                # The finite table repeats state expressions and introduces a
                # Select, equality, coordinate and constant for each extra arm.
                table_size += 4 + self.expression_size(values[-1].expression)
            if values[-1].status == 'unresolved':
                return self.incomplete_loop(record, expected, (minimum, extent, *values))
            if table_size > self.limit:
                return self.oversized_loop(record, expected, (minimum, extent, *values))
            expression = values[-1].expression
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
