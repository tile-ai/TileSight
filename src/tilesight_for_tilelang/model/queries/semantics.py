"""Small, source-only semantic index used by workload and region projection."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from functools import cached_property

from tilesight_for_tilelang.contracts.relations import semantic_region_ancestors, semantic_region_preorder
from tilesight_for_tilelang.model.queries.values import SemanticValueIndex
from tilesight_for_tilelang.vnext_schema import KernelPlan, ResolvedPhase, SemanticOperationFact


@dataclass(frozen=True)
class ExpressionDependencies:
    """Transitive facts that can change one semantic expression's value."""

    variable_names: tuple[str, ...] = ()
    access_ids: tuple[str, ...] = ()
    effect_call_ids: tuple[str, ...] = ()
    unresolved_expression_ids: tuple[str, ...] = ()

    @property
    def depends_on_runtime_state(self) -> bool:
        return bool(
            self.access_ids or self.effect_call_ids or self.unresolved_expression_ids
        )


@dataclass(frozen=True)
class SourceSemanticIndex:
    semantic: KernelPlan

    @cached_property
    def values(self) -> SemanticValueIndex:
        return SemanticValueIndex(self.semantic)

    def enabled_phase_ids(
        self, phases: Iterable[ResolvedPhase], bindings: dict[str, int]
    ) -> frozenset[str]:
        """Keep unknown branches; omit only phases proved wholly inactive.

        Periodic DAG and full RegionIR must use this same source predicate proof.
        The semantic tree itself retains all operations for auditing.
        """
        return frozenset(
            phase.id
            for phase in phases
            if not phase.semantic_region_ids
            or any(
                self.region_enabled(region, bindings)
                for region in phase.semantic_region_ids
            )
        )

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "regions", {item.id: item for item in self.semantic.regions}
        )
        object.__setattr__(
            self, "loops", {item.id: item for item in self.semantic.loops}
        )
        object.__setattr__(self, "axes", {item.id: item for item in self.semantic.axes})
        object.__setattr__(
            self, "expressions", {item.id: item for item in self.semantic.expressions}
        )
        object.__setattr__(
            self, "controls", {item.id: item for item in self.semantic.controls}
        )
        object.__setattr__(
            self, "accesses", {item.id: item for item in self.semantic.accesses}
        )
        result_calls = {
            result_id: call
            for call in self.semantic.calls
            for result_id in call.result_expr_ids
        }
        object.__setattr__(self, "result_calls", result_calls)
        object.__setattr__(
            self,
            "preorder",
            semantic_region_preorder(
                self.semantic.regions, self.semantic.root_region_id
            ),
        )
        ancestors = {
            item.id: frozenset(
                (item.id, *semantic_region_ancestors(self.semantic.regions, item.id))
            )
            for item in self.semantic.regions
        }
        object.__setattr__(self, "ancestor_ids", ancestors)
        branch_conditions: dict[str, list[tuple[str, bool]]] = {
            item.id: [] for item in self.semantic.regions
        }
        branch_controls: dict[str, list[tuple[str, str, bool]]] = {
            item.id: [] for item in self.semantic.regions
        }
        for control in self.semantic.controls:
            if (
                control.kind != "conditional_branch"
                or control.condition_expr_id is None
            ):
                continue
            for region_id, ancestor_ids in ancestors.items():
                if control.true_region_id in ancestor_ids:
                    branch_conditions[region_id].append(
                        (control.condition_expr_id, True)
                    )
                    branch_controls[region_id].append(
                        (control.id, control.condition_expr_id, True)
                    )
                elif control.false_region_id in ancestor_ids:
                    branch_conditions[region_id].append(
                        (control.condition_expr_id, False)
                    )
                    branch_controls[region_id].append(
                        (control.id, control.condition_expr_id, False)
                    )
        object.__setattr__(
            self,
            "branch_conditions",
            {key: tuple(value) for key, value in branch_conditions.items()},
        )
        object.__setattr__(
            self,
            "branch_controls_by_region",
            {key: tuple(value) for key, value in branch_controls.items()},
        )
        expression_variables: dict[str, tuple[str, ...]] = {}

        def variables(item_id: str, stack: frozenset[str]) -> tuple[str, ...]:
            if item_id in expression_variables:
                return expression_variables[item_id]
            if item_id in stack or item_id not in self.expressions:
                raise ValueError(f"unresolved expression node {item_id!r}")
            item = self.expressions[item_id]
            opcode = item.opcode.lower()
            for prefix in ("tirx.", "tir."):
                if opcode.startswith(prefix):
                    opcode = opcode.removeprefix(prefix)
            values = []
            if opcode.startswith("var:"):
                values.append(opcode.split(":", 1)[1])
            for child in item.operand_ids:
                values.extend(variables(child, stack | {item_id}))
            result = tuple(dict.fromkeys(values))
            expression_variables[item_id] = result
            return result

        for expression_id in self.expressions:
            variables(expression_id, frozenset())
        object.__setattr__(self, "expression_variables_by_id", expression_variables)

        expression_dependencies: dict[str, ExpressionDependencies] = {}

        def dependencies(item_id: str, stack: frozenset[str]) -> ExpressionDependencies:
            if item_id in expression_dependencies:
                return expression_dependencies[item_id]
            if item_id in stack or item_id not in self.expressions:
                return ExpressionDependencies(unresolved_expression_ids=(item_id,))
            item = self.expressions[item_id]
            variables_found: list[str] = []
            accesses_found: list[str] = []
            effect_calls_found: list[str] = []
            unresolved_found: list[str] = []
            opcode = item.opcode.lower()
            for prefix in ("tirx.", "tir."):
                if opcode.startswith(prefix):
                    opcode = opcode.removeprefix(prefix)
            if opcode.startswith("var:"):
                variables_found.append(opcode.split(":", 1)[1])
            if item.expression_class == "unknown":
                unresolved_found.append(item.id)
            if item.access_leaf_id is not None:
                accesses_found.append(item.access_leaf_id)
                access = self.accesses.get(item.access_leaf_id)
                if access is None:
                    unresolved_found.append(item.access_leaf_id)
                else:
                    for index_id in access.index_root_ids:
                        child = dependencies(index_id, stack | {item_id})
                        variables_found.extend(child.variable_names)
                        accesses_found.extend(child.access_ids)
                        effect_calls_found.extend(child.effect_call_ids)
                        unresolved_found.extend(child.unresolved_expression_ids)
            call = self.result_calls.get(item_id)
            if call is not None and any(
                effect
                in {
                    "memory_read",
                    "memory_write",
                    "atomic",
                    "control",
                    "sync",
                    "opaque",
                }
                for effect in call.effect_set
            ):
                effect_calls_found.append(call.id)
            for child_id in item.operand_ids:
                child = dependencies(child_id, stack | {item_id})
                variables_found.extend(child.variable_names)
                accesses_found.extend(child.access_ids)
                effect_calls_found.extend(child.effect_call_ids)
                unresolved_found.extend(child.unresolved_expression_ids)
            result = ExpressionDependencies(
                tuple(dict.fromkeys(variables_found)),
                tuple(dict.fromkeys(accesses_found)),
                tuple(dict.fromkeys(effect_calls_found)),
                tuple(dict.fromkeys(unresolved_found)),
            )
            expression_dependencies[item_id] = result
            return result

        for expression_id in self.expressions:
            dependencies(expression_id, frozenset())
        object.__setattr__(
            self, "expression_dependencies_by_id", expression_dependencies
        )

    def ancestors(self, region_id: str) -> tuple[str, ...]:
        if region_id not in self.ancestor_ids:
            raise KeyError(f"unknown semantic region {region_id!r}")
        return tuple(
            item for item in semantic_region_ancestors(self.semantic.regions, region_id)
        )

    def descendant(self, region_id: str, ancestor_id: str) -> bool:
        return ancestor_id in self.ancestor_ids.get(region_id, ())

    def expression_variables(self, expression_id: str | None) -> tuple[str, ...]:
        if expression_id is None:
            return ()
        if expression_id not in self.expression_variables_by_id:
            raise ValueError(f"unresolved expression node {expression_id!r}")
        return self.expression_variables_by_id[expression_id]

    def expression_dependencies(
        self, expression_id: str | None
    ) -> ExpressionDependencies:
        if expression_id is None:
            return ExpressionDependencies()
        if expression_id not in self.expression_dependencies_by_id:
            return ExpressionDependencies(unresolved_expression_ids=(expression_id,))
        return self.expression_dependencies_by_id[expression_id]

    def evaluate_expression(
        self,
        expression_id: str,
        bindings: dict[str, int],
        buffer_values: dict[str, int] | None = None,
    ) -> int:
        if self.quantity_resolver is not None:
            owners = [op.region_id for op in self.semantic.operations
                      if expression_id in self.values.operation_roots(op.id)]
            region = owners[0] if len(set(owners)) == 1 else self.semantic.root_region_id
            value = self.quantity_resolver.evaluate(expression_id, region)
            if type(value.exact) in (int, bool):
                return int(value.exact)
            raise ValueError(f"quantity is not exact at {expression_id}: {value.reason}")
        def visit(item_id: str, stack: frozenset[str]) -> int:
            if item_id in stack or item_id not in self.expressions:
                raise ValueError(f"unresolved integer expression {item_id!r}")
            item = self.expressions[item_id]
            if type(item.literal) in {int, bool}:
                return int(item.literal)
            if getattr(item, "definition_id", None) is not None:
                return visit(
                    self.values.definition(item.definition_id).value_expr_id,
                    stack | {item_id},
                )
            opcode = item.opcode.lower()
            for prefix in ("tirx.", "tir."):
                if opcode.startswith(prefix):
                    opcode = opcode.removeprefix(prefix)
            if opcode.startswith("var:"):
                name = opcode.split(":", 1)[1]
                if name in bindings:
                    return bindings[name]
            if opcode == "buffer.load" and item.access_leaf_id is not None:
                access = next(
                    (
                        access
                        for access in self.semantic.accesses
                        if access.id == item.access_leaf_id
                    ),
                    None,
                )
                if access is not None and access.buffer_id in (buffer_values or {}):
                    return int((buffer_values or {})[access.buffer_id])
            children = tuple(
                visit(child, stack | {item_id}) for child in item.operand_ids
            )
            if opcode.startswith("var:"):
                name = opcode.split(":", 1)[1]
                if len(children) == 1:
                    return children[0]
                raise ValueError(f"unbound symbolic variable {name!r}")
            if opcode in {"add", "+"} and len(children) == 2:
                return children[0] + children[1]
            if opcode in {"sub", "-"} and len(children) == 2:
                return children[0] - children[1]
            if opcode in {"mul", "*"} and len(children) == 2:
                return children[0] * children[1]
            if opcode in {"div", "floordiv", "//"} and len(children) == 2:
                return children[0] // children[1]
            if opcode in {"mod", "floormod", "%"} and len(children) == 2:
                return children[0] % children[1]
            if opcode in {"ceildiv", "ceil.div"} and len(children) == 2:
                return (children[0] + children[1] - 1) // children[1]
            if opcode in {"min", "minimum"} and len(children) == 2:
                return min(children)
            if opcode in {"max", "maximum"} and len(children) == 2:
                return max(children)
            if opcode in {"cast", "reinterpret"} and len(children) == 1:
                return children[0]
            if (
                opcode
                in {
                    "select",
                    "if.then.else",
                    "tirx.if.then.else",
                    "tir.if_then_else",
                }
                and len(children) == 3
            ):
                return children[1] if children[0] else children[2]
            comparisons = {
                "eq": lambda a, b: a == b,
                "==": lambda a, b: a == b,
                "ne": lambda a, b: a != b,
                "!=": lambda a, b: a != b,
                "lt": lambda a, b: a < b,
                "<": lambda a, b: a < b,
                "le": lambda a, b: a <= b,
                "<=": lambda a, b: a <= b,
                "gt": lambda a, b: a > b,
                ">": lambda a, b: a > b,
                "ge": lambda a, b: a >= b,
                ">=": lambda a, b: a >= b,
            }
            if opcode in comparisons and len(children) == 2:
                return int(comparisons[opcode](children[0], children[1]))
            if opcode in {"and", "logical_and"} and len(children) == 2:
                return int(bool(children[0]) and bool(children[1]))
            if opcode in {"or", "logical_or"} and len(children) == 2:
                return int(bool(children[0]) or bool(children[1]))
            if opcode in {"not", "logical_not"} and len(children) == 1:
                return int(not bool(children[0]))
            raise ValueError(f"unsupported integer expression opcode {item.opcode!r}")

        return visit(expression_id, frozenset())

    @cached_property
    def quantity_resolver(self):
        """Projected profiles use the shared, use-site-aware value engine."""
        root = self.regions[self.semantic.root_region_id]
        details = getattr(getattr(root, 'source', None), 'details', {})
        if details.get('workload_value_schema') != '1':
            return None  # Historical frozen bundles predate parameter identities.
        from tilesight_for_tilelang.model.values.resolver import WorkloadValueResolver, parse_input_values
        parameters, tensors, _ = parse_input_values(self.semantic,
            details.get('workload_parameters', {}), details.get('workload_input_values', {}))
        return WorkloadValueResolver(self.semantic, parameters, tensors)

    def branch_side(self, region_id: str, control: object) -> str | None:
        if control.true_region_id and self.descendant(
            region_id, control.true_region_id
        ):
            return "true"
        if control.false_region_id and self.descendant(
            region_id, control.false_region_id
        ):
            return "false"
        return None

    def region_enabled(self, region_id: str, bindings: dict[str, int]) -> bool:
        for expression_id, expected in self.branch_conditions.get(region_id, ()):
            truth = self.condition_truth(expression_id, bindings, region_id)
            if truth is not None and truth != expected:
                return False
        return True

    def condition_truth(
        self, expression_id: str, bindings: dict[str, int], region_id: str
    ) -> bool | None:
        """Prove a predicate over its enclosing integer loop ranges.

        Unknown or overlapping ranges remain unresolved. Extent alone does not
        imply a zero loop origin: bounds use the extractor's explicit axis_min.
        """
        if self.quantity_resolver is not None:
            for control in self.semantic.controls:
                if control.condition_expr_id == expression_id:
                    if 'workload_condition_truth' in control.source.details:
                        return bool(control.source.details['workload_condition_truth'])
                    value = self.quantity_resolver.evaluate(expression_id, control.region_id)
                    return bool(value.exact) if value.exact is not None else None
            value = self.quantity_resolver.evaluate(expression_id, region_id)
            return bool(value.exact) if value.exact is not None else None
        try:
            return bool(self.evaluate_expression(expression_id, bindings))
        except (ValueError, ArithmeticError):
            pass
        ranges = {
            name: (value, value)
            for name, value in bindings.items()
            if type(value) in {int, bool}
        }
        enclosing = self.ancestor_ids.get(region_id, frozenset())
        for loop in self.semantic.loops:
            if loop.region_id not in enclosing or loop.axis_id is None:
                continue
            axis = self.axes[loop.axis_id]
            start = axis.source.details.get("axis_min")
            if type(start) is int and type(axis.extent) is int and axis.extent > 0:
                ranges.setdefault(axis.name.lower(), (start, start + axis.extent - 1))

        def visit(item_id: str, stack: frozenset[str]) -> tuple[int, int] | None:
            if item_id in stack or item_id not in self.expressions:
                return None
            item = self.expressions[item_id]
            if type(item.literal) in {int, bool}:
                return int(item.literal), int(item.literal)
            if getattr(item, "definition_id", None) is not None:
                return visit(
                    self.values.definition(item.definition_id).value_expr_id,
                    stack | {item_id},
                )
            opcode = item.opcode.lower().removeprefix("tirx.").removeprefix("tir.")
            if opcode.startswith("var:") and opcode[4:] in ranges:
                return ranges[opcode[4:]]
            children = [visit(child, stack | {item_id}) for child in item.operand_ids]
            if not children or any(child is None for child in children):
                return None
            if opcode.startswith("var:") and len(children) == 1:
                return children[0]
            if len(children) != 2:
                return None
            (a, b), (c, d) = children
            if opcode in {"add", "+"}:
                return a + c, b + d
            if opcode in {"sub", "-"}:
                return a - d, b - c
            if opcode in {"mul", "*"}:
                values = (a * c, a * d, b * c, b * d)
                return min(values), max(values)
            if opcode in {"floordiv", "//"} and c == d and c > 0:
                return a // c, b // c
            if opcode in {"lt", "le", "gt", "ge", "eq", "ne"}:
                if opcode in {"gt", "ge"}:
                    a, b, c, d = c, d, a, b
                    opcode = {"gt": "lt", "ge": "le"}[opcode]
                if opcode == "lt":
                    return (1, 1) if b < c else (0, 0) if a >= d else (0, 1)
                if opcode == "le":
                    return (1, 1) if b <= c else (0, 0) if a > d else (0, 1)
                equal = (
                    (1, 1) if a == b == c == d else (0, 0) if b < c or d < a else (0, 1)
                )
                return equal if opcode == "eq" else (1 - equal[1], 1 - equal[0])
            return None

        value = visit(expression_id, frozenset())
        return bool(value[0]) if value is not None and value[0] == value[1] else None

    def operation_enabled(
        self, operation: SemanticOperationFact, bindings: dict[str, int]
    ) -> bool:
        for loop in self.semantic.loops:
            if loop.trip_count == 0 and self.descendant(
                operation.region_id, loop.region_id
            ):
                return False
        return self.region_enabled(operation.region_id, bindings)


__all__ = ["SourceSemanticIndex"]
