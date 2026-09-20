"""Finite, actor-local integer state over the common quantity interpreter.

Only scalar dependencies of source control/address/quantity expressions are
tracked. Sparse per-target histories provide immutable before-operation views
without copying the state map for every event. Unknown values never fall back
to a textual previous writer.
"""
from bisect import bisect_right
from collections import defaultdict
from math import prod

from tilesight_for_tilelang.contracts.source.finite_state import FiniteScalarWrite
from tilesight_for_tilelang.contracts.source.inputs import QuantityValue


def _state_query_roots(semantic):
    """Typed expression inputs consumed by control/address/quantity queries.

    Primitive arguments can be the sole owner of a control expression. Their
    expression IDs belong here even when no ControlFact duplicates that use.
    Buffer operand fact IDs, primitive results and general numeric operation
    or store values are not roots; matrix computation is not state execution.
    """
    roots = []
    for control in semantic.controls:
        roots.extend(control.token_expr_ids)
        if control.condition_expr_id:
            roots.append(control.condition_expr_id)
    for operation in semantic.operations:
        if operation.primitive_payload is not None:
            for argument in operation.primitive_payload.arguments:
                roots.extend(argument.value_expr_ids)
    for access in semantic.accesses:
        roots.extend(access.index_root_ids)
        roots.extend(x for x in access.source.details.get("region_shape_expr_ids", ()) if x)
        if access.predicate_expr_id:
            roots.append(access.predicate_expr_id)
    for loop in semantic.loops:
        if loop.trip_count_expr_id:
            roots.append(loop.trip_count_expr_id)
    for axis in semantic.axes:
        roots.extend(axis.source.details[key] for key in ("extent_expr_id", "axis_min_expr_id")
                     if axis.source.details.get(key))
    return list(dict.fromkeys(roots))


class FiniteScalarState:
    def __init__(self, resolver, actor_id, axis_ids=(), participants=(), *, expression_roots=()):
        self.resolver = resolver
        self.actor_id = actor_id
        self.axis_ids = tuple(axis_ids)
        self.participants = tuple(participants)
        self.sequence = 0
        self.writes = []
        self.history = defaultdict(list)
        self.definitions = {d.id: d for d in resolver.semantic.variable_definitions}
        self.by_operation = defaultdict(list)
        for definition in self.definitions.values():
            self.by_operation[definition.owner_operation_id].append(definition)
        eligible = {
            b.id for b in resolver.semantic.buffers
            if b.scope in {"local", "scalar_state", "register"}
            and b.dtype.startswith(("int", "uint", "bool"))
            and all(type(n) is int for n in b.shape) and prod(b.shape) == 1
        }
        roots = [*_state_query_roots(resolver.semantic), *expression_roots]
        self.buffer_ids, self.definition_ids = set(), set()
        visited = set()
        while roots:
            eid = roots.pop()
            if eid in visited:
                continue
            visited.add(eid)
            expression = resolver.expressions.get(eid)
            if expression is None:
                continue
            roots.extend(expression.operand_ids)
            if expression.definition_id:
                definition = self.definitions[expression.definition_id]
                self.definition_ids.add(definition.id)
                roots.append(definition.value_expr_id)
            if expression.access_leaf_id:
                access = resolver.accesses[expression.access_leaf_id]
                if access.buffer_id in eligible and access.buffer_id not in self.buffer_ids:
                    self.buffer_ids.add(access.buffer_id)
                    for writer in resolver.semantic.accesses:
                        if writer.buffer_id == access.buffer_id and writer.access_kind != "read":
                            roots.extend(writer.index_root_ids)
                            if writer.value_root_id:
                                roots.append(writer.value_root_id)

    @property
    def active(self):
        return bool(self.buffer_ids or self.definition_ids)

    def view(self, sequence=None):
        return FiniteScalarView(self, self.sequence if sequence is None else sequence)

    def _value(self, expression_id, region_id, coordinates):
        query = self.resolver.at_axis_values(coordinates).with_finite_state(self.view())
        value = query.evaluate(expression_id, region_id)
        if type(value.exact) is not int:
            return None, value.reason or "noninteger_finite_scalar_state"
        # A single actor view must not collapse lane-varying private state.
        if self.resolver.values.bound_axis_ids((expression_id,)) & set(self.axis_ids):
            for lane in self.participants:
                other = query.at_axis_values(dict(zip(self.axis_ids, lane))).evaluate(expression_id, region_id)
                if other.exact != value.exact:
                    return None, "nonuniform_finite_scalar_state"
        return value.exact, None

    def apply(self, operation, coordinates):
        """Commit definitions/writes after the operation's issue-state query."""
        pending = []
        for definition in self.by_operation.get(operation.id, ()):
            if definition.id in self.definition_ids:
                value, reason = self._value(definition.value_expr_id, definition.region_id, coordinates)
                pending.append((definition.id, "definition", value, reason))
        for aid in operation.access_ids:
            access = self.resolver.accesses[aid]
            if access.buffer_id not in self.buffer_ids or access.access_kind == "read":
                continue
            query = self.resolver.at_axis_values(coordinates).with_finite_state(self.view())
            indices = [query.evaluate(e, operation.region_id).exact for e in access.index_root_ids]
            if any(type(n) is not int or n != 0 for n in indices):
                raise ValueError(f"finite_scalar_write_index_unproved:{aid}")
            if access.access_kind != "write" or not access.value_root_id:
                value, reason = None, "unsupported_finite_scalar_write"
            else:
                value, reason = self._value(access.value_root_id, operation.region_id, coordinates)
            pending.append((access.buffer_id, "buffer", value, reason))
        if len({(target, kind) for target, kind, _, _ in pending}) != len(pending):
            raise ValueError(f"ambiguous_finite_scalar_write:{operation.id}")
        for target, kind, value, reason in pending:
            self.sequence += 1
            record = FiniteScalarWrite(self.actor_id, self.sequence, target, kind, value,
                                       operation.id, operation.region_id,
                                       tuple(sorted((a, v) for a, v in coordinates.items() if a not in self.axis_ids)), reason)
            self.writes.append(record)
            self.history[(kind, target)].append(record)

class FiniteScalarView:
    def __init__(self, state, sequence):
        self.state, self.sequence = state, sequence

    def _lookup(self, kind, target):
        rows = self.state.history.get((kind, target), ())
        position = bisect_right(rows, self.sequence, key=lambda row: row.sequence)
        if position == 0:
            return QuantityValue(facts=(target,), reason="uninitialized_finite_scalar_state")
        row = rows[position - 1]
        return QuantityValue(row.value, row.value, (target, row.source_fact_id), reason=row.reason)

    def read(self, access, indices):
        if access.buffer_id not in self.state.buffer_ids:
            return None
        if any(type(i.exact) is not int or i.exact != 0 for i in indices):
            return QuantityValue(facts=(access.id,), reason="finite_scalar_read_index_unproved")
        return self._lookup("buffer", access.buffer_id)

    def definition(self, definition_id):
        return self._lookup("definition", definition_id) if definition_id in self.state.definition_ids else None


def finite_state_queries(resolver, synchronization):
    """Build sparse replay indices once, then query each action's before-state."""
    states = {}
    for domain in synchronization.actor_domains:
        state = FiniteScalarState(
            resolver, domain.actor_id, domain.axis_ids, domain.participating_coordinates,
            expression_roots=tuple(v.extent_expression_id for v in synchronization.loop_visits
                                   if v.extent_expression_id),
        )
        states[domain.actor_id] = state
    for record in synchronization.state_writes:
        state = states.get(record.actor_id)
        if state is not None:
            state.history[(record.target_kind, record.target_id)].append(record)
    points = {p.action_id: p for p in synchronization.state_points}

    def query(action_id, fallback):
        point = points.get(action_id)
        if point is None:
            return fallback
        return fallback.with_finite_state(states[point.actor_id].view(point.sequence))
    return query
