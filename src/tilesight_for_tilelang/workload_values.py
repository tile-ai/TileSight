"""Demand-driven integer values over the existing semantic fact graph.

This module evaluates modeling quantities, never the kernel's numeric outputs.
Input values describe entry state; memory writes invalidate that state normally.
"""

from __future__ import annotations

import math
import operator
from copy import copy
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from .semantic_order import semantic_region_ancestors, semantic_region_preorder
from .semantic_values import SemanticValueIndex


class SourceValueError(ValueError):
    """Stable public failure with machine-readable missing-input provenance."""

    def __init__(self, code: str, message: str, **details: Any):
        super().__init__(message)
        self.code = code
        self.boundary = "source.workload_values"
        self.details = details

    def payload(self) -> dict[str, Any]:
        return dict(
            code=self.code,
            boundary=self.boundary,
            exception_type=type(self).__name__,
            message=str(self),
            details=self.details,
        )


@dataclass(frozen=True)
class QuantityValue:
    """Interval plus provenance; missing endpoints are genuinely unknown."""

    lower: int | float | None = None
    upper: int | float | None = None
    facts: tuple[str, ...] = ()
    inputs: tuple[str, ...] = ()
    reason: str | None = None

    @property
    def exact(self) -> int | float | None:
        return (
            self.lower if self.lower is not None and self.lower == self.upper else None
        )

    @classmethod
    def constant(cls, value: int | float | bool, *facts: str) -> QuantityValue:
        return cls(
            int(value) if type(value) is bool else value,
            int(value) if type(value) is bool else value,
            tuple(facts),
        )


def _merged(lower, upper, *values: QuantityValue, reason=None) -> QuantityValue:
    return QuantityValue(
        lower,
        upper,
        tuple(dict.fromkeys(f for v in values for f in v.facts)),
        tuple(dict.fromkeys(f for v in values for f in v.inputs)),
        reason,
    )


@dataclass(frozen=True)
class ConcreteTensorValue:
    shape: tuple[int, ...]
    values: tuple[int | float | bool, ...]
    uniform: bool = False

    def lookup(
        self, indices: tuple[QuantityValue, ...], input_id: str
    ) -> QuantityValue:
        if len(indices) != len(self.shape):
            return QuantityValue(inputs=(input_id,), reason="input_index_rank_mismatch")
        if any(
            v.exact is not None and (type(v.exact) is not int or not 0 <= v.exact < n)
            for v, n in zip(indices, self.shape)
        ):
            return QuantityValue(inputs=(input_id,), reason="input_index_out_of_bounds")
        if not self.values:
            return QuantityValue(inputs=(input_id,), reason="empty_input_read")
        if self.uniform:
            return QuantityValue(self.values[0], self.values[0], inputs=(input_id,))
        if all(type(v.exact) is int for v in indices):
            position = 0
            for value, size in zip(indices, self.shape):
                position = position * size + value.exact
            result = self.values[position]
            return QuantityValue(result, result, inputs=(input_id,))
        # This is a range over the supplied entry contents, not a guessed value.
        return QuantityValue(min(self.values), max(self.values), inputs=(input_id,))


def _number(value: Any) -> bool:
    return type(value) in (int, bool) or type(value) is float and math.isfinite(value)


def external_scalar_id(details):
    """Canonical identity; names are only the unambiguous public lookup key."""
    if "parameter_index" in details:
        return ("parameter", details["parameter_index"])
    if "shape_parameter_index" in details and "shape_dimension" in details:
        return ("shape", details["shape_parameter_index"], details["shape_dimension"])
    return None


def external_scalar_registry(semantic):
    registry = {}
    root = next(r for r in semantic.regions if r.id == semantic.root_region_id)
    for spec in root.source.details.get("scalar_parameters", ()):
        registry.setdefault(spec["name"], set()).add(("parameter", spec["index"]))
    for expr in semantic.expressions:
        details = expr.source.details
        identity = external_scalar_id(details)
        if "external_symbol_name" in details and identity is not None:
            registry.setdefault(details["external_symbol_name"], set()).add(identity)
    return registry


def parse_input_values(
    semantic, parameters: Mapping[str, Any], supplied: Mapping[str, Any] | None
):
    """Bind public names once to explicit external identities; never workspace."""
    if supplied is not None and not isinstance(supplied, Mapping):
        raise SourceValueError("SOURCE_INPUT_INVALID", "input_values must be an object")
    external = {}
    for buffer in semantic.buffers:
        details = dict(buffer.source.details)
        if "parameter_index" in details:
            external.setdefault(buffer.name, []).append(buffer)
    scalar_specs = dict(semantic.regions[0].source.details).get("scalar_parameters", ())
    scalar_names = {}
    for item in scalar_specs:
        scalar_names.setdefault(item["name"], []).append(item)
    registry = external_scalar_registry(semantic)
    for name in parameters:
        if name in registry and len(registry[name]) != 1:
            raise SourceValueError(
                "SOURCE_INPUT_INVALID", "ambiguous external scalar binding", input=name
            )
    scalars = dict(parameters)
    tensors = {}
    records = []
    for name, value in sorted((supplied or {}).items()):
        identities = registry.get(name, set())
        if len(identities) > 1:
            raise SourceValueError(
                "SOURCE_INPUT_INVALID", "ambiguous external scalar binding", input=name
            )
        candidates = external.get(name, ())
        if candidates and name in registry:
            raise SourceValueError(
                "SOURCE_INPUT_INVALID",
                "name identifies both scalar and tensor parameters",
                input=name,
            )
        if not candidates and len(identities) == 1:
            identity = next(iter(identities))
            if identity[0] == "shape":
                if type(value) is not int or value < 0:
                    raise SourceValueError(
                        "SOURCE_INPUT_INVALID", "shape extent requires a nonnegative integer", input=name
                    )
                if name in scalars and scalars[name] != value:
                    raise SourceValueError(
                        "SOURCE_INPUT_INVALID", "conflicting shape input", input=name
                    )
                scalars[name] = value
                records.append(dict(name=name, external_identity=identity, value=value))
                continue
        if not candidates and name in scalar_names and _number(value):
            if len(scalar_names[name]) != 1:
                raise SourceValueError(
                    "SOURCE_INPUT_INVALID",
                    "ambiguous scalar parameter name",
                    input=name,
                )
            dtype = scalar_names[name][0].get("dtype", "")
            if dtype.startswith(("int", "uint", "bool")) and type(value) not in (
                int,
                bool,
            ):
                raise SourceValueError(
                    "SOURCE_INPUT_INVALID",
                    "integer scalar requires an integer value",
                    input=name,
                )
            if name in scalars and scalars[name] != value:
                raise SourceValueError(
                    "SOURCE_INPUT_INVALID", "conflicting scalar input", input=name
                )
            scalars[name] = value
            records.append(
                dict(
                    name=name,
                    parameter_index=scalar_names[name][0]["index"],
                    value=value,
                )
            )
            continue
        if len(candidates) != 1:
            raise SourceValueError(
                "SOURCE_INPUT_INVALID",
                "input must identify one external parameter",
                input=name,
                allowed=sorted(set(external) | set(scalar_names)),
            )
        buffer = candidates[0]
        if not isinstance(value, Mapping) or value.get("kind") not in {
            "tensor",
            "uniform_tensor",
        }:
            raise SourceValueError(
                "SOURCE_INPUT_INVALID",
                "tensor input needs kind, shape and contents",
                input=name,
            )
        shape = value.get("shape")
        if not isinstance(shape, (tuple, list)) or any(
            type(n) is not int or n < 0 for n in shape
        ):
            raise SourceValueError(
                "SOURCE_INPUT_INVALID", "invalid tensor shape", input=name
            )
        if len(shape) != len(buffer.shape) or any(
            type(n) is int and n != m for n, m in zip(buffer.shape, shape)
        ):
            raise SourceValueError(
                "SOURCE_INPUT_INVALID", "tensor shape conflicts with TIR", input=name
            )
        uniform = value["kind"] == "uniform_tensor"
        values = [value.get("value")] if uniform else value.get("values")
        if not isinstance(values, (list, tuple)) or any(not _number(x) for x in values):
            raise SourceValueError(
                "SOURCE_INPUT_INVALID",
                "tensor contents must be finite numbers",
                input=name,
            )
        if not uniform and len(values) != math.prod(shape):
            raise SourceValueError(
                "SOURCE_INPUT_INVALID", "tensor content size mismatch", input=name
            )
        if buffer.dtype.startswith(("int", "uint", "bool")) and any(
            type(v) not in (int, bool) for v in values
        ):
            raise SourceValueError(
                "SOURCE_INPUT_INVALID",
                "integer tensor needs integer contents",
                input=name,
            )
        if buffer.dtype.startswith(("int", "uint")):
            bits = int(buffer.dtype.removeprefix("uint").removeprefix("int"))
            low, high = (
                (0, (1 << bits) - 1)
                if buffer.dtype.startswith("uint")
                else (-(1 << (bits - 1)), (1 << (bits - 1)) - 1)
            )
            if any(v < low or v > high for v in values):
                raise SourceValueError(
                    "SOURCE_INPUT_INVALID",
                    "integer tensor content is out of dtype range",
                    input=name,
                )
        tensors[buffer.id] = ConcreteTensorValue(tuple(shape), tuple(values), uniform)
        records.append(
            dict(
                name=name,
                buffer_fact_id=buffer.id,
                parameter_index=buffer.source.details["parameter_index"],
                description={
                    "kind": value["kind"],
                    "shape": list(shape),
                    **({"value": values[0]} if uniform else {"values": list(values)}),
                },
            )
        )
    by_position = {
        b.source.details["parameter_index"]: b
        for b in semantic.buffers
        if "parameter_index" in b.source.details
    }
    for expression in semantic.expressions:
        details = expression.source.details
        if (
            "shape_parameter_index" not in details
            or "external_symbol_name" not in details
        ):
            continue
        buffer = by_position.get(details["shape_parameter_index"])
        if buffer is None or buffer.id not in tensors:
            continue
        name = details["external_symbol_name"]
        value = tensors[buffer.id].shape[details["shape_dimension"]]
        if name in scalars and scalars[name] != value:
            raise SourceValueError(
                "SOURCE_INPUT_INVALID",
                "input shape conflicts with scalar binding",
                input=name,
            )
        scalars[name] = value
    return scalars, tensors, tuple(records)


class WorkloadValueResolver:
    """Read-only, use-site scoped queries; no name-to-buffer-content inference."""

    def __init__(self, semantic, parameters=None, tensors=None):
        self.semantic = semantic
        self.values = SemanticValueIndex(semantic)
        self.expressions = self.values.expressions
        self.parameters = dict(parameters or {})
        self.axis_values = {}
        registry = external_scalar_registry(semantic)
        self.scalar_values = {
            next(iter(ids)): self.parameters[name]
            for name, ids in registry.items()
            if len(ids) == 1 and name in self.parameters
        }
        self.ambiguous_scalar_names = {
            name for name, ids in registry.items() if len(ids) != 1
        }
        self.tensors = dict(tensors or {})
        self.axes = {x.id: x for x in semantic.axes}
        self.buffers = {x.id: x for x in semantic.buffers}
        self.accesses = {x.id: x for x in semantic.accesses}
        self.regions = {x.id: x for x in semantic.regions}
        self.preorder = {
            r: i
            for i, r in enumerate(
                semantic_region_preorder(semantic.regions, semantic.root_region_id)
            )
        }
        self.ancestors = {
            r: set((r, *semantic_region_ancestors(semantic.regions, r)))
            for r in self.regions
        }
        self.operation_by_access = {
            a: op for op in semantic.operations for a in op.access_ids
        }
        self.expr_regions = {
            expr: op.region_id
            for op in semantic.operations
            for expr in self.values.operation_roots(op.id)
        }

    def at_axis_values(self, values: Mapping[str, int]):
        """Return an isolated iteration query, keyed by axis fact ID, not name.

        Shared indices are read-only. This never binds a tensor's contents or
        rewrites the semantic tree, and cannot leak a lane into another query.
        """
        for axis_id, value in values.items():
            axis = self.axes.get(axis_id)
            if axis is None or type(value) is not int:
                raise ValueError("iteration query requires known axis IDs and integers")
            start = axis.source.details.get("axis_min")
            if type(start) is not int or type(axis.extent) is not int:
                raise ValueError("iteration query requires a concrete axis range")
            if not start <= value < start + axis.extent:
                raise ValueError("iteration query is outside the semantic axis range")
        result = copy(self)
        result.axis_values = {**self.axis_values, **values}
        return result

    def evaluate(
        self, expression_id: str, region_id: str, stack=frozenset()
    ) -> QuantityValue:
        key = (expression_id, region_id)
        if key in stack:
            return QuantityValue(facts=(expression_id,), reason="cyclic_state")
        expression = self.expressions.get(expression_id)
        if expression is None:
            return QuantityValue(facts=(expression_id,), reason="missing_expression")
        stack = stack | {key}
        if _number(expression.literal):
            return QuantityValue.constant(expression.literal, expression_id)
        if expression.definition_id:
            definition = self.values.definition(expression.definition_id)
            return self.evaluate(definition.value_expr_id, definition.region_id, stack)
        opcode = expression.opcode.removeprefix("tirx.").removeprefix("tir.")
        if opcode.startswith("var:"):
            details = dict(expression.source.details)
            axis = self.axes.get(details.get("bound_axis_fact_id"))
            if axis is not None:
                if axis.id in self.axis_values:
                    return QuantityValue.constant(self.axis_values[axis.id], expression_id, axis.id)
                start = axis.source.details.get("axis_min")
                if type(start) is int and type(axis.extent) is int and axis.extent > 0:
                    return QuantityValue(
                        start, start + axis.extent - 1, (expression_id, axis.id)
                    )
                return QuantityValue(
                    facts=(expression_id, axis.id), reason="symbolic_axis_range"
                )
            external_name = details.get("external_symbol_name")
            if external_name is not None:
                if external_name in self.ambiguous_scalar_names:
                    raise SourceValueError(
                        "SOURCE_INPUT_INVALID",
                        "ambiguous external scalar name",
                        input=external_name,
                    )
                identity = external_scalar_id(details)
                if identity is None:
                    return QuantityValue(
                        facts=(expression_id,), reason="missing_parameter_identity"
                    )
                value = self.scalar_values.get(identity)
                if _number(value):
                    return QuantityValue(
                        value, value, (expression_id,), (external_name,)
                    )
                return QuantityValue(
                    facts=(expression_id,),
                    inputs=(external_name,),
                    reason="missing_external_scalar",
                )
            return QuantityValue(
                facts=(expression_id,), reason="missing_variable_identity"
            )
        if opcode == "buffer.load" and expression.access_leaf_id:
            return self._read(
                self.accesses[expression.access_leaf_id], region_id, stack
            )
        args = expression.operand_ids
        if opcode in {"select", "if_then_else", "if.then.else"} and len(args) == 3:
            condition = self.evaluate(args[0], region_id, stack)
            if condition.exact is not None:
                result = self.evaluate(
                    args[1 if condition.exact else 2], region_id, stack
                )
                return _merged(
                    result.lower, result.upper, condition, result, reason=result.reason
                )
            yes, no = (self.evaluate(a, region_id, stack) for a in args[1:])
            lo = (
                min(yes.lower, no.lower)
                if yes.lower is not None and no.lower is not None
                else None
            )
            hi = (
                max(yes.upper, no.upper)
                if yes.upper is not None and no.upper is not None
                else None
            )
            return _merged(lo, hi, condition, yes, no)
        values = [self.evaluate(a, region_id, stack) for a in args]
        result = self._operation(opcode, expression.dtype, values)
        return _merged(
            result.lower,
            result.upper,
            QuantityValue(facts=(expression_id,)),
            result,
            reason=result.reason,
        )

    def _read(self, access, region_id, stack):
        buffer = self.buffers[access.buffer_id]
        indices = tuple(
            self.evaluate(i, region_id, stack) for i in access.index_root_ids
        )
        writers = []
        for other in self.semantic.accesses:
            op = self.operation_by_access.get(other.id)
            if (
                other.buffer_id != buffer.id
                or other.access_kind not in {"write", "read_write", "atomic"}
                or op is None
            ):
                continue
            if self.region_disabled(op.region_id, stack):
                continue
            if self.preorder.get(op.region_id, -1) >= self.preorder.get(region_id, 0):
                continue
            writers.append((op, other))
        for op, write in sorted(
            writers, key=lambda x: self.preorder[x[0].region_id], reverse=True
        ):
            target = tuple(
                self.evaluate(i, op.region_id, stack) for i in write.index_root_ids
            )
            if len(indices) == len(target) and any(
                a.exact is not None and b.exact is not None and a.exact != b.exact
                for a, b in zip(indices, target)
            ):
                continue
            # The writer's branch/loop context must dominate this use; otherwise
            # memory has multiple possible reaching states, not a last-textual value.
            contexts = {
                r
                for r in self.ancestors[op.region_id]
                if self.regions[r].kind
                in {"branch", "loop", "pipelined_loop", "persistent_loop"}
            }
            for control in self.semantic.controls:
                if (
                    control.kind == "conditional_branch"
                    and control.condition_expr_id
                    and control.region_id in contexts
                ):
                    truth = self.evaluate(
                        control.condition_expr_id, control.region_id, stack
                    )
                    if truth.exact is not None:
                        contexts.difference_update(
                            (
                                control.region_id,
                                control.true_region_id,
                                control.false_region_id,
                            )
                        )
            same_element = len(indices) == len(target) and all(
                a.exact is not None and a.exact == b.exact
                for a, b in zip(indices, target)
            )
            if (
                contexts.issubset(self.ancestors.get(region_id, set()))
                and same_element
                and write.value_root_id
                and write.access_kind == "write"
            ):
                entered_loops = {
                    r
                    for r in self.ancestors.get(region_id, set())
                    - self.ancestors[op.region_id]
                    if self.regions[r].kind
                    in {"loop", "pipelined_loop", "persistent_loop"}
                }
                if any(
                    other.buffer_id == buffer.id
                    and other.access_kind in {"write", "read_write", "atomic"}
                    and entered_loops
                    & self.ancestors.get(
                        self.operation_by_access[other.id].region_id, set()
                    )
                    and not self.region_disabled(
                        self.operation_by_access[other.id].region_id, stack
                    )
                    for other in self.semantic.accesses
                    if other.id in self.operation_by_access
                ):
                    return QuantityValue(
                        facts=(access.id, write.id), reason="loop_carried_state"
                    )
                value = self.evaluate(write.value_root_id, op.region_id, stack)
                return _merged(
                    value.lower,
                    value.upper,
                    QuantityValue(facts=(access.id, write.id, op.id)),
                    value,
                    reason=value.reason,
                )
            return QuantityValue(
                facts=(access.id, write.id), reason="data_dependent_state"
            )
        # Any write in an enclosing loop can be from a previous iteration.
        for other in self.semantic.accesses:
            op = self.operation_by_access.get(other.id)
            if (
                op is None
                or other.buffer_id != buffer.id
                or other.access_kind not in {"write", "read_write", "atomic"}
            ):
                continue
            if self.region_disabled(op.region_id, stack):
                continue
            shared = self.ancestors.get(op.region_id, set()) & self.ancestors.get(
                region_id, set()
            )
            if any(
                self.regions[r].kind in {"loop", "pipelined_loop", "persistent_loop"}
                for r in shared
            ):
                return QuantityValue(
                    facts=(access.id, other.id), reason="loop_carried_state"
                )
        if buffer.id in self.tensors:
            result = self.tensors[buffer.id].lookup(indices, buffer.name)
            return _merged(
                result.lower,
                result.upper,
                QuantityValue(facts=(access.id, buffer.id)),
                result,
                reason=result.reason,
            )
        external = "parameter_index" in buffer.source.details
        return QuantityValue(
            facts=(access.id, buffer.id),
            inputs=(buffer.name,) if external else (),
            reason="missing_tensor_contents" if external else "unresolved_memory_state",
        )

    def region_disabled(self, region_id, stack=frozenset()):
        ancestors = self.ancestors.get(region_id, set())
        for control in self.semantic.controls:
            if control.kind != "conditional_branch" or not control.condition_expr_id:
                continue
            side = (
                True
                if control.true_region_id in ancestors
                else False
                if control.false_region_id in ancestors
                else None
            )
            if side is not None:
                truth = self.evaluate(
                    control.condition_expr_id, control.region_id, stack
                )
                if truth.exact is not None and bool(truth.exact) != side:
                    return True
        return False

    @staticmethod
    def _operation(opcode, dtype, values):
        if not values:
            return QuantityValue(reason=f"unsupported_expression:{opcode}")
        if opcode in {"min", "max"} and len(values) == 2:
            a, b = values
            if opcode == "min":
                lows = [v.lower for v in values]
                ups = [v.upper for v in values if v.upper is not None]
                return _merged(
                    min(lows) if all(x is not None for x in lows) else None,
                    min(ups) if ups else None,
                    *values,
                )
            lows = [v.lower for v in values if v.lower is not None]
            ups = [v.upper for v in values]
            return _merged(
                max(lows) if lows else None,
                max(ups) if all(x is not None for x in ups) else None,
                *values,
            )
        if opcode == "cast" and len(values) == 1:
            value = values[0]
            if value.exact is not None and dtype.startswith(("int", "uint")):
                bits = int(dtype.removeprefix("uint").removeprefix("int"))
                n = int(value.exact) % (1 << bits)
                if dtype.startswith("int") and n >= 1 << (bits - 1):
                    n -= 1 << bits
                return _merged(n, n, value)
            if dtype.startswith(("int", "uint")):
                bits = int(dtype.removeprefix("uint").removeprefix("int"))
                low, high = (
                    (0, (1 << bits) - 1)
                    if dtype.startswith("uint")
                    else (-(1 << (bits - 1)), (1 << (bits - 1)) - 1)
                )
                if (
                    value.lower is not None
                    and value.upper is not None
                    and low <= value.lower <= value.upper <= high
                ):
                    return _merged(value.lower, value.upper, value)
            return _merged(None, None, value, reason="unsupported_quantity_cast")
        exact_ops = {
            "add": operator.add,
            "sub": operator.sub,
            "mul": operator.mul,
            "floordiv": operator.floordiv,
            "div": lambda a, b: (abs(a) // abs(b)) * (-1 if (a < 0) != (b < 0) else 1),
            "floormod": operator.mod,
            "mod": lambda a, b: (
                a - ((abs(a) // abs(b)) * (-1 if (a < 0) != (b < 0) else 1)) * b
            ),
            "eq": operator.eq,
            "ne": operator.ne,
            "lt": operator.lt,
            "le": operator.le,
            "gt": operator.gt,
            "ge": operator.ge,
            "and": lambda a, b: bool(a) and bool(b),
            "or": lambda a, b: bool(a) or bool(b),
            "bitwise_and": operator.and_,
            "bitwise_or": operator.or_,
            "bitwise_xor": operator.xor,
            "shift_left": operator.lshift,
            "shift_right": operator.rshift,
        }
        if (
            len(values) == 2
            and opcode in exact_ops
            and all(v.exact is not None for v in values)
        ):
            try:
                n = exact_ops[opcode](*(v.exact for v in values))
                return _merged(
                    int(n) if type(n) is bool else n,
                    int(n) if type(n) is bool else n,
                    *values,
                )
            except (ArithmeticError, TypeError, ValueError):
                return _merged(
                    None, None, *values, reason="invalid_quantity_arithmetic"
                )
        if (
            len(values) == 1
            and opcode in {"not", "neg"}
            and values[0].exact is not None
        ):
            n = int(not values[0].exact) if opcode == "not" else -values[0].exact
            return _merged(n, n, *values)
        if len(values) == 2:
            a, b = values
            if opcode in {"lt", "le", "gt", "ge", "eq", "ne"} and all(
                v.lower is not None and v.upper is not None for v in values
            ):
                x, y, z, w = a.lower, a.upper, b.lower, b.upper
                comparison = opcode
                if comparison in {"gt", "ge"}:
                    x, y, z, w = z, w, x, y
                    comparison = {"gt": "lt", "ge": "le"}[comparison]
                if comparison == "lt":
                    bounds = (1, 1) if y < z else (0, 0) if x >= w else (0, 1)
                elif comparison == "le":
                    bounds = (1, 1) if y <= z else (0, 0) if x > w else (0, 1)
                else:
                    bounds = (
                        (1, 1)
                        if x == y == z == w
                        else (0, 0)
                        if y < z or w < x
                        else (0, 1)
                    )
                    if comparison == "ne":
                        bounds = (1 - bounds[1], 1 - bounds[0])
                return _merged(*bounds, *values)
            if opcode == "add":
                return _merged(
                    a.lower + b.lower
                    if a.lower is not None and b.lower is not None
                    else None,
                    a.upper + b.upper
                    if a.upper is not None and b.upper is not None
                    else None,
                    *values,
                )
            if opcode == "sub":
                return _merged(
                    a.lower - b.upper
                    if a.lower is not None and b.upper is not None
                    else None,
                    a.upper - b.lower
                    if a.upper is not None and b.lower is not None
                    else None,
                    *values,
                )
            if opcode == "floordiv" and b.exact is not None and b.exact > 0:
                return _merged(
                    a.lower // b.exact if a.lower is not None else None,
                    a.upper // b.exact if a.upper is not None else None,
                    *values,
                )
            if opcode in {"mod", "floormod"} and b.exact is not None and b.exact > 0:
                low = (
                    0
                    if opcode == "floormod" or a.lower is not None and a.lower >= 0
                    else -b.exact + 1
                )
                return _merged(low, b.exact - 1, *values)
            if opcode == "mul" and all(
                v.lower is not None and v.upper is not None for v in values
            ):
                products = [
                    x * y for x in (a.lower, a.upper) for y in (b.lower, b.upper)
                ]
                return _merged(min(products), max(products), *values)
        return _merged(
            None,
            None,
            *values,
            reason=next(
                (v.reason for v in values if v.reason),
                f"unsupported_expression:{opcode}",
            ),
        )

    def require_count(self, expression_id, region_id):
        value = self.evaluate(expression_id, region_id)
        selected = value.exact if value.exact is not None else value.upper
        if type(selected) is int:
            return (
                max(0, selected),
                value,
                "exact" if value.exact is not None else "maximum_workload",
            )
        code = (
            "SOURCE_INPUT_REQUIRED"
            if value.inputs
            and any(
                i not in self.parameters
                and not any(
                    b.name == i and b.id in self.tensors for b in self.buffers.values()
                )
                for i in value.inputs
            )
            else "SOURCE_VALUE_UNSUPPORTED"
        )
        raise SourceValueError(
            code,
            "cannot determine required workload count",
            expression_id=expression_id,
            region_id=region_id,
            required_inputs=value.inputs,
            evidence_ids=value.facts,
            reason=value.reason,
        )


__all__ = [
    "ConcreteTensorValue",
    "QuantityValue",
    "SourceValueError",
    "WorkloadValueResolver",
    "parse_input_values",
]
