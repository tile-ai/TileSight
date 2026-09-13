"""Single definition/reference index over canonical semantic facts.

Value traversal follows references. Compute ownership stops at references and
at independently owned call roots. The index never copies or rewrites the AST.
"""

import json
from dataclasses import asdict, dataclass
from types import MappingProxyType
from typing import Any

from tilesight_for_tilelang.contracts import canonical_json

PURE_VALUE_EFFECTS = frozenset({"pure_arithmetic", "conversion", "sfu"})


@dataclass(frozen=True)
class SemanticValueIndex:
    semantic: Any

    def __post_init__(self):
        semantic = self.semantic
        object.__setattr__(
            self,
            "expressions",
            MappingProxyType({x.id: x for x in semantic.expressions}),
        )
        object.__setattr__(
            self,
            "definitions",
            MappingProxyType({x.id: x for x in semantic.variable_definitions}),
        )
        object.__setattr__(
            self, "operations", MappingProxyType({x.id: x for x in semantic.operations})
        )
        object.__setattr__(
            self,
            "definition_by_operation",
            MappingProxyType(
                {x.owner_operation_id: x for x in self.definitions.values()}
            ),
        )
        owners = {}
        # Independently emitted call operations own the call, not a wrapping Bind.
        for op in sorted(
            semantic.operations, key=lambda x: x.id in self.definition_by_operation
        ):
            for root in op.value_root_ids:
                owners.setdefault(root, op.id)
        object.__setattr__(self, "root_owners", MappingProxyType(owners))
        object.__setattr__(self, "_live", self._find_live())

    def definition(self, definition_id):
        return self.definitions[definition_id]

    def references_to(self, definition_id):
        return tuple(
            x.id for x in self.expressions.values() if x.definition_id == definition_id
        )

    def children(self, expression_id):
        expr = self.expressions[expression_id]
        if expr.definition_id is None:
            return expr.operand_ids
        definition = self.definition(expr.definition_id)
        if expr.operand_ids != (definition.value_expr_id,):
            raise ValueError(f"definition reference mismatch: {expr.id}")
        return (definition.value_expr_id,)

    def value_dependencies(self, expression_id):
        seen, pending = set(), [expression_id]
        while pending:
            current = pending.pop()
            if current in seen:
                continue
            seen.add(current)
            pending.extend(self.children(current))
        return tuple(sorted(seen))

    def operation_roots(self, operation_id):
        op = self.operations[operation_id]
        roots = list(op.value_root_ids)
        accesses = {x.id: x for x in self.semantic.accesses}
        for access_id in op.access_ids:
            access = accesses[access_id]
            roots.extend(access.index_root_ids)
            roots.extend(
                x for x in (access.value_root_id, access.predicate_expr_id) if x
            )
        if op.primitive_payload:
            for argument in op.primitive_payload.arguments:
                roots.extend(argument.value_expr_ids)
        return tuple(dict.fromkeys(roots))

    def bound_axis_ids(self, roots):
        """Resolve lexical loop-variable identities recorded by the TIR extractor.

        Display names are deliberately not used: nested loops can reuse names.
        """
        axes = {item.id for item in self.semantic.axes}
        result = set()
        for root in roots:
            for expression_id in self.value_dependencies(root):
                expression = self.expressions[expression_id]
                axis_id = dict(expression.source.details).get("bound_axis_fact_id")
                if axis_id is not None:
                    if axis_id not in axes:
                        raise ValueError(f"expression {expression_id} references unknown axis {axis_id}")
                    result.add(axis_id)
        return frozenset(result)

    def owned_compute_nodes(self, operation_id, roots=None):
        result, seen = [], set()
        roots = self.operations[operation_id].value_root_ids if roots is None else roots
        pending = list(roots)
        while pending:
            current = pending.pop()
            if current in seen:
                continue
            seen.add(current)
            expr = self.expressions[current]
            if expr.definition_id is not None:
                self.definition(expr.definition_id)
                continue
            if expr.opcode.startswith("var:") and expr.operand_ids:
                raise ValueError(
                    "local variable reference has no definition identity; re-extract source IR"
                )
            owner = self.root_owners.get(current)
            if owner is not None and owner != operation_id:
                continue
            result.append(current)
            pending.extend(expr.operand_ids)
        return tuple(result)

    def required_owner_operations(self, operation_id):
        return tuple(
            owner
            for owner in self.owner_operations_for_roots(
                self.operation_roots(operation_id)
            )
            if owner != operation_id
        )

    def owner_operations_for_roots(self, roots):
        owners = set()
        for root in roots:
            for expr_id in self.value_dependencies(root):
                expr = self.expressions[expr_id]
                if expr.definition_id is not None:
                    owners.add(self.definition(expr.definition_id).owner_operation_id)
                owner = self.root_owners.get(expr_id)
                if owner:
                    owners.add(owner)
        return tuple(sorted(owners))

    @staticmethod
    def control_roots(control):
        return tuple(
            x
            for x in (
                control.condition_expr_id,
                control.work_assignment_expr_id,
                *control.token_expr_ids,
            )
            if x is not None
        )

    def _pure_definition(self, definition):
        op = self.operations[definition.owner_operation_id]
        if op.side_effect_status != "pure" or op.access_ids:
            return False
        calls = {
            root: call for call in self.semantic.calls for root in call.result_expr_ids
        }
        for expr_id in self.value_dependencies(definition.value_expr_id):
            expr = self.expressions[expr_id]
            if expr.expression_class == "unknown" or expr.access_leaf_id is not None:
                return False
            call = calls.get(expr_id)
            if call and (
                call.resolution != "exact" or set(call.effect_set) - PURE_VALUE_EFFECTS
            ):
                return False
        return True

    def _find_live(self):
        roots = []
        for op in self.operations.values():
            definition = self.definition_by_operation.get(op.id)
            if definition is None or not self._pure_definition(definition):
                roots.extend(self.operation_roots(op.id))
        for control in self.semantic.controls:
            roots.extend(self.control_roots(control))
        # Address, loop extent, layout and annotation expressions are observable
        # even if they are not operation value roots.
        for access in self.semantic.accesses:
            roots.extend(access.index_root_ids)
            if access.predicate_expr_id:
                roots.append(access.predicate_expr_id)
        for loop in self.semantic.loops:
            if loop.trip_count_expr_id:
                roots.append(loop.trip_count_expr_id)
        for annotation in self.semantic.annotations:
            roots.extend(annotation.value_expr_ids)
        for layout in self.semantic.layouts:
            roots.extend(layout.mapping_expr_ids)
        live = set()
        for root in roots:
            for expr_id in self.value_dependencies(root):
                ref = self.expressions[expr_id].definition_id
                if ref:
                    live.add(ref)
        live.update(
            d.id for d in self.definitions.values() if not self._pure_definition(d)
        )
        return frozenset(live)

    def live_definition_ids(self):
        return self._live

    def unused_definition_operation_ids(self):
        return frozenset(
            d.owner_operation_id
            for d in self.definitions.values()
            if d.id not in self._live
        )

    def payload(self):
        payload = {
            "schema_version": "semantic-values/v1",
            "liveness_scope": "original pure-definition references; chargeable Work is selected by work_observability",
            "definitions": [
                {
                    **asdict(d),
                    "references": self.references_to(d.id),
                    "live": d.id in self._live,
                    "disposition": "work"
                    if d.id in self._live
                    else "unused_pure_definition",
                }
                for d in self.definitions.values()
            ],
        }
        return json.loads(canonical_json(payload))
