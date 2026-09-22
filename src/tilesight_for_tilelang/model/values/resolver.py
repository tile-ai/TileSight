"""Demand-driven integer values over the existing semantic fact graph.

This module evaluates modeling quantities, never the kernel's numeric outputs.
Input values describe entry state; memory writes invalidate that state normally.
"""

from __future__ import annotations

from tilesight_for_tilelang.contracts.source.inputs import (SourceValueError, QuantityValue, ConcreteTensorValue)
import math
import operator
from copy import copy
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from tilesight_for_tilelang.contracts.relations import semantic_region_ancestors, semantic_region_preorder
from tilesight_for_tilelang.model.queries.values import SemanticValueIndex
from tilesight_for_tilelang.model.values.guards import matching_guard_contexts






def _merged(lower, upper, *values: QuantityValue, reason=None) -> QuantityValue:
    return QuantityValue(
        lower,
        upper,
        tuple(dict.fromkeys(f for v in values for f in v.facts)),
        tuple(dict.fromkeys(f for v in values for f in v.inputs)),
        reason,
    )




def _number(value: Any) -> bool:
    return type(value) in (int, bool) or type(value) is float and math.isfinite(value)


def external_scalar_id(details):
    """Canonical identity; display names need not be unique."""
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


def validate_scalar_descriptor(specs, label, descriptor):
    """Resolve an explicit input against this PrimFunc's scalar parameter table.

    Shared by source analysis and the test runner's runtime argument assembly.
    The caller's label is provenance, never an alias for a TIR display name.
    """
    if not isinstance(descriptor, Mapping) or set(descriptor) != {
        "kind", "parameter_index", "dtype", "value"
    } or descriptor.get("kind") != "scalar":
        raise SourceValueError("SOURCE_INPUT_INVALID", "invalid scalar descriptor", input=label)
    index = descriptor["parameter_index"]
    candidates = [s for s in specs if s["index"] == index]
    if type(index) is not int or index < 0 or len(candidates) != 1:
        raise SourceValueError("SOURCE_INPUT_INVALID", "unknown scalar parameter index",
                               input=label, parameter_index=index)
    spec = candidates[0]
    if descriptor["dtype"] != spec["dtype"]:
        raise SourceValueError("SOURCE_INPUT_INVALID", "scalar dtype conflicts with TIR",
                               input=label, parameter_index=index, expected_dtype=spec["dtype"])
    _validate_scalar_value(descriptor["value"], spec["dtype"], label)
    return spec


def _validate_scalar_value(value, dtype, label):
    if not _number(value):
        raise SourceValueError("SOURCE_INPUT_INVALID", "scalar requires a finite number", input=label)
    if dtype.startswith(("int", "uint", "bool")):
        if type(value) not in (int, bool):
            raise SourceValueError("SOURCE_INPUT_INVALID", "integer scalar requires an integer value", input=label)
        if dtype == "bool":
            low, high = 0, 1
        else:
            bits = int(dtype.removeprefix("uint").removeprefix("int"))
            low, high = ((0, (1 << bits) - 1) if dtype.startswith("uint")
                         else (-(1 << (bits - 1)), (1 << (bits - 1)) - 1))
        if not low <= value <= high:
            raise SourceValueError("SOURCE_INPUT_INVALID", "scalar value is out of dtype range", input=label)


def parse_input_values(
    semantic, parameters: Mapping[str, Any], supplied: Mapping[str, Any] | None
):
    """Bind names or scalar descriptors to external identities; never workspace."""
    if supplied is not None and not isinstance(supplied, Mapping):
        raise SourceValueError("SOURCE_INPUT_INVALID", "input_values must be an object")
    external = {}
    for buffer in semantic.buffers:
        details = dict(buffer.source.details)
        if "parameter_index" in details:
            external.setdefault(buffer.name, []).append(buffer)
    root = next(r for r in semantic.regions if r.id == semantic.root_region_id)
    scalar_specs = root.source.details.get("scalar_parameters", ())
    scalar_names = {}
    for item in scalar_specs:
        scalar_names.setdefault(item["name"], []).append(item)
    registry = external_scalar_registry(semantic)
    for name, value in parameters.items():
        if _number(value) and name in registry and len(registry[name]) != 1:
            raise SourceValueError(
                "SOURCE_INPUT_INVALID", "ambiguous external scalar binding", input=name
            )
    scalars = dict(parameters)
    tensors = {}
    records = []
    identity_values = {
        next(iter(identities)): parameters[name]
        for name, identities in registry.items()
        if len(identities) == 1 and name in parameters and _number(parameters[name])
    }

    def bind_identity(identity, value, label):
        if identity in identity_values and identity_values[identity] != value:
            raise SourceValueError("SOURCE_INPUT_INVALID", "conflicting scalar identity input",
                                   input=label, external_identity=identity)
        identity_values[identity] = value

    for name, value in sorted((supplied or {}).items()):
        if isinstance(value, Mapping) and value.get("kind") == "scalar":
            spec = validate_scalar_descriptor(scalar_specs, name, value)
            identity = ("parameter", spec["index"])
            bind_identity(identity, value["value"], name)
            records.append(dict(name=name, parameter_index=spec["index"],
                                external_identity=identity, tir_name=spec["name"],
                                dtype=spec["dtype"], value=value["value"], description=dict(value)))
            continue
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
                bind_identity(identity, value, name)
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
            _validate_scalar_value(value, dtype, name)
            if name in scalars and scalars[name] != value:
                raise SourceValueError(
                    "SOURCE_INPUT_INVALID", "conflicting scalar input", input=name
                )
            scalars[name] = value
            bind_identity(("parameter", scalar_names[name][0]["index"]), value, name)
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


def replay_workload_resolver(semantic, parameters=None):
    """Restore entry identities for downstream work, predicates and addresses."""
    root = next(r for r in semantic.regions if r.id == semantic.root_region_id)
    stored = dict(root.source.details.get("workload_parameters", {}))
    registry = external_scalar_registry(semantic)
    for key, value in (parameters or {}).items():
        if key in registry and key in stored and stored[key] != value:
            raise SourceValueError("SOURCE_INPUT_INVALID", "conflicting replay scalar binding", input=key)
        stored[key] = value
    parameters, tensors, records = parse_input_values(
        semantic, stored, root.source.details.get("workload_input_values", {})
    )
    return WorkloadValueResolver(semantic, parameters, tensors, scalar_bindings=records)


class WorkloadValueResolver:
    """Read-only, use-site scoped queries; no name-to-buffer-content inference."""

    def __init__(self, semantic, parameters=None, tensors=None, *, scalar_bindings=()):
        self.semantic = semantic
        self.values = SemanticValueIndex(semantic)
        self.expressions = self.values.expressions
        self.parameters = dict(parameters or {})
        self.axis_values = {}
        self.finite_state = None
        registry = external_scalar_registry(semantic)
        self.scalar_values = {
            next(iter(ids)): self.parameters[name]
            for name, ids in registry.items()
            if len(ids) == 1 and name in self.parameters and _number(self.parameters[name])
        }
        self.ambiguous_scalar_names = {
            name for name, ids in registry.items() if len(ids) != 1
        }
        self.scalar_input_labels = {
            next(iter(ids)): name for name, ids in registry.items()
            if len(ids) == 1 and name in self.parameters and _number(self.parameters[name])
        }
        for record in scalar_bindings:
            if "buffer_fact_id" in record:
                continue
            identity = (tuple(record["external_identity"]) if "external_identity" in record
                        else ("parameter", record["parameter_index"]))
            value = record["value"]
            if identity in self.scalar_values and self.scalar_values[identity] != value:
                raise SourceValueError("SOURCE_INPUT_INVALID", "conflicting scalar identity input",
                                       input=record["name"], external_identity=identity)
            self.scalar_values[identity] = value
            self.scalar_input_labels.setdefault(identity, record["name"])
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

    def with_finite_state(self, view):
        """Bind an explicit immutable before-operation view of local scalars."""
        result = copy(self)
        result.finite_state = view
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
            if self.finite_state is not None:
                value = self.finite_state.definition(expression.definition_id)
                if value is not None:
                    return value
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
                if external_name in self.ambiguous_scalar_names and _number(self.parameters.get(external_name)):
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
                        value, value, (expression_id,),
                        (self.scalar_input_labels.get(identity, external_name),)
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
        if self.finite_state is not None:
            value = self.finite_state.read(access, indices)
            if value is not None:
                return value
        writers = []
        for other in self.semantic.accesses:
            op = self.operation_by_access.get(other.id)
            if (
                other.buffer_id != buffer.id
                or other.access_kind not in {"write", "read_write", "atomic"}
                or op is None
            ):
                continue
            if self.preorder.get(op.region_id, -1) >= self.preorder.get(region_id, 0):
                continue
            if self.region_disabled(op.region_id, stack):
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
            guard_evidence = ()
            if not contexts.issubset(self.ancestors.get(region_id, set())):
                matched_contexts, guard_evidence = matching_guard_contexts(
                    self, op.region_id, region_id
                )
                contexts.difference_update(matched_contexts)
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
                    QuantityValue(facts=(access.id, write.id, op.id, *guard_evidence)),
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
            shared = self.ancestors.get(op.region_id, set()) & self.ancestors.get(
                region_id, set()
            )
            if any(
                self.regions[r].kind in {"loop", "pipelined_loop", "persistent_loop"}
                for r in shared
            ):
                if self.region_disabled(op.region_id, stack):
                    continue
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
        if opcode == "address.from_value" and len(values) == 1:
            return values[0]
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
            if (
                opcode == "div"
                and dtype in {f"{sign}int{bits}" for sign in ("", "u") for bits in (8, 16, 32, 64)}
                and type(b.exact) is int and b.exact > 0
                and type(a.lower) is int and type(a.upper) is int
            ):
                bits = int(dtype.removeprefix("uint").removeprefix("int"))
                low, high = ((0, (1 << bits) - 1) if dtype.startswith("uint")
                             else (-(1 << (bits - 1)), (1 << (bits - 1)) - 1))
                if low <= a.lower <= a.upper <= high and b.exact <= high:
                    # Positive constant division is monotone, but integer TIR
                    # div truncates toward zero (unlike // for negatives).
                    # Keep integer arithmetic even for values above 2**53.
                    bounds = tuple((abs(n) // b.exact) * (-1 if n < 0 else 1)
                                   for n in (a.lower, a.upper))
                    return _merged(*bounds, *values)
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
