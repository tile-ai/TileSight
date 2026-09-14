"""Architecture-independent interpretation of semantic operations as Work."""

from __future__ import annotations

import ast
import operator
import re
from collections import Counter
from dataclasses import replace
from fractions import Fraction
from itertools import product
from math import ceil, prod
from typing import Any

from tilesight_for_tilelang.contracts.core import Diagnostic
from tilesight_for_tilelang.model.semantics.literals import LossyLiteralProjectionError, literal_runtime_value
from tilesight_for_tilelang.model.queries.values import SemanticValueIndex
from tilesight_for_tilelang.vnext_schema import SemanticOperationFact
from tilesight_for_tilelang.contracts.work import (
    AccessProjectionSet,
    InterpretedWork,
    JsonFields,
    LogicalWorkSpec,
    MultiplicityLedger,
    MultiplicityLedgerEntry,
    MultiplicityMirror,
    PhaseWorkProjection,
    WorkAxisOwnership,
    WorkDomainOwnership,
    WorkEvidence,
    WorkFacet,
)
from tilesight_for_tilelang.model.lowering.transfer_contracts import (
    COPY_CONVERSION_KEY,
    CopyConversion,
    copy_conversion,
    copy_storage_dtype,
    AccessStreamProjectionSet,
    ExactAccessStreamFact,
    ResolvedExecutionDomainFact,
    UnresolvedAccessStreamFact,
)

WORK_SCHEMA = "tl.work/v1"
_COMPARE_OPS = {"eq", "ne", "lt", "le", "gt", "ge"}
_SELECT_OPS = {"select", "if.then.else", "tirx.if.then.else", "where"}
_SFU_TOKENS = ("exp", "log", "tanh", "sin", "cos", "sqrt", "rsqrt", "rcp")


def _scalar_participation(operation, facts, thread_axes, bindings):
    """Count scalar side-effect participants independently of operand addresses.

    Known predicates select lanes. Unresolved predicates retain a per-operation
    upper bound, not a claim about data distribution or atomic contention.
    Loop multiplicity remains owned by the existing Work/finite-loop ledger.
    """
    semantic = facts.semantic
    regions = {r.id: r for r in semantic.regions}
    ancestors, region_id = set(), operation.region_id
    while region_id in regions:
        ancestors.add(region_id)
        region_id = regions[region_id].parent_id
    conditions = []
    for control in getattr(semantic, "controls", ()):
        if control.kind != "conditional_branch" or not control.condition_expr_id:
            continue
        if control.true_region_id in ancestors:
            conditions.append((control.id, control.condition_expr_id, True, control.region_id))
        elif control.false_region_id in ancestors:
            conditions.append((control.id, control.condition_expr_id, False, control.region_id))
    total = prod(_resolve_dimension(axis.extent, bindings) for axis in thread_axes)
    evidence = tuple(x for c in conditions for x in c[:2])
    if not conditions:
        return total, total, "exact", evidence

    from tilesight_for_tilelang.model.values.resolver import WorkloadValueResolver, parse_input_values

    root = regions[semantic.root_region_id]
    parameters = dict(root.source.details.get("workload_parameters", {}))
    parameters.update(bindings)
    parameters, tensors, _ = parse_input_values(
        semantic, parameters, root.source.details.get("workload_input_values", {})
    )
    resolver = WorkloadValueResolver(semantic, parameters, tensors)
    # Flatten only logically conjunctive constraints. This keeps a known lane
    # guard usable even when another conjunct depends on unavailable data.
    terms = []
    def conjuncts(control_id, expr_id, expected, where):
        expr = resolver.expressions[expr_id]
        opcode = expr.opcode.removeprefix("tirx.").removeprefix("tir.")
        if (opcode == "and" and expected or opcode == "or" and not expected):
            for child in expr.operand_ids:
                conjuncts(control_id, child, expected, where)
        else:
            terms.append((control_id, expr_id, expected, where))
    for condition in conditions:
        conjuncts(*condition)
    pending, data_unknown = [], False
    for control_id, expr_id, expected, where in terms:
        value = resolver.evaluate(expr_id, where)
        if value.exact is not None:
            if bool(value.exact) != expected:
                return 0, total, "exact", evidence
        elif value.lower is None or value.upper is None:
            # There is no bounded value to specialize by lane. Preserve the
            # possible-work bound; do not attempt to execute tensor algorithms.
            data_unknown = True
        else:
            pending.append((control_id, expr_id, expected, where))
    if not pending:
        return total, total, "upper_bound" if data_unknown else "exact", evidence
    ranges = []
    for axis in thread_axes:
        start = axis.source.details.get("axis_min")
        if type(start) is not int or type(axis.extent) is not int:
            return total, total, "upper_bound", evidence
        ranges.append(range(start, start + axis.extent))
    selected, unresolved = 0, data_unknown
    for coordinates in product(*ranges):
        query = resolver.at_axis_values(dict(zip((a.id for a in thread_axes), coordinates)))
        active, unknown = True, False
        for _, expr_id, expected, where in pending:
            value = query.evaluate(expr_id, where)
            if value.exact is None:
                unknown = True
            elif bool(value.exact) != expected:
                active = False
                break
        if active:
            selected += 1
            unresolved |= unknown
    return selected, total, "upper_bound" if unresolved and selected else "exact", evidence


def semantic_kind_to_work_kind(kind: str) -> str | None:
    """Return the generic Work kind owned by a semantic operation kind.

    This is the single routing table shared by interpretation and audit gates.
    ``None`` means that no built-in Work component currently owns the semantic
    kind; it is not a kernel-family classification.
    """

    if kind in {"copy", "memory"}:
        return "transfer"
    if kind == "contraction":
        return "contraction"
    if kind == "reduction":
        return "reduction"
    if kind in {"primitive", "arithmetic", "elementwise", "fill"}:
        return "pointwise"
    return None


def _token(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", ".", value).strip(".")


def _diagnostic(code: str, message: str) -> Diagnostic:
    return Diagnostic(
        code=code,
        severity="error",
        message=message,
        category="unsupported",
        stage="work_interpret",
        boundary="adapter.lowering.work",
    )


def _dtype_bytes(dtype: str) -> int | None:
    normalized = dtype.strip().lower()
    lanes = 1
    lane_match = re.search(r"x([0-9]+)$", normalized)
    if lane_match:
        lanes = int(lane_match.group(1))
        normalized = normalized[: lane_match.start()]
    aliases = {
        "bool": 1,
        "handle": 8,
        "half": 2,
        "float": 4,
        "double": 8,
        "bfloat16": 2,
        "complex64": 8,
        "complex128": 16,
        "float8_e4m3fn": 1,
        "float8_e4m3fnuz": 1,
        "float8_e5m2": 1,
        "float8_e5m2fnuz": 1,
    }
    if normalized in aliases:
        return aliases[normalized] * lanes
    match = re.fullmatch(r"(?:u?int|float)([0-9]+)", normalized)
    if match is None:
        return None
    bits = int(match.group(1))
    return bits // 8 * lanes if bits > 0 and bits % 8 == 0 else None


def _resolve_dimension(value: int | str, bindings: dict[str, Any]) -> int | None:
    if type(value) is int:
        return value if value >= 0 else None
    bound = bindings.get(value)
    if type(bound) is int:
        return bound if bound >= 0 else None
    try:
        node = ast.parse(value, mode="eval").body
    except (SyntaxError, TypeError):
        return None

    binary = {
        ast.Add: operator.add,
        ast.Sub: operator.sub,
        ast.Mult: operator.mul,
        ast.FloorDiv: operator.floordiv,
        ast.Mod: operator.mod,
    }
    unary = {ast.UAdd: operator.pos, ast.USub: operator.neg}

    def evaluate(item: ast.AST) -> int:
        if isinstance(item, ast.Constant) and type(item.value) is int:
            return item.value
        if isinstance(item, ast.Name):
            candidate = bindings.get(item.id)
            if type(candidate) is not int:
                raise ValueError(item.id)
            return candidate
        if (
            isinstance(item, ast.Subscript)
            and isinstance(item.value, ast.Name)
            and isinstance(item.slice, ast.Constant)
            and type(item.slice.value) is int
        ):
            candidate = bindings.get(item.value.id)
            if type(candidate) is not int:
                raise ValueError(item.value.id)
            return candidate
        if isinstance(item, ast.BinOp) and type(item.op) in binary:
            lhs = evaluate(item.left)
            rhs = evaluate(item.right)
            if isinstance(item.op, (ast.FloorDiv, ast.Mod)) and rhs == 0:
                raise ValueError("division by zero")
            return int(binary[type(item.op)](lhs, rhs))
        if isinstance(item, ast.UnaryOp) and type(item.op) in unary:
            return int(unary[type(item.op)](evaluate(item.operand)))
        if (
            isinstance(item, ast.Call)
            and isinstance(item.func, ast.Name)
            and item.func.id in {"min", "max"}
            and item.args
            and not item.keywords
        ):
            values = tuple(evaluate(argument) for argument in item.args)
            return min(values) if item.func.id == "min" else max(values)
        raise ValueError(type(item).__name__)

    try:
        resolved = evaluate(node)
    except (ArithmeticError, ValueError):
        return None
    return resolved if resolved >= 0 else None


def _shape_product(
    shape: tuple[int | str, ...], bindings: dict[str, Any]
) -> int | None:
    dimensions = tuple(_resolve_dimension(item, bindings) for item in shape)
    if any(item is None for item in dimensions):
        return None
    return prod(item for item in dimensions if item is not None)


def _payload_literals(operation: SemanticOperationFact) -> dict[str, Any]:
    if operation.primitive_payload is None:
        return {}
    result: dict[str, Any] = {}
    for item in operation.primitive_payload.arguments:
        try:
            result[item.name] = literal_runtime_value(item.literal)
        except LossyLiteralProjectionError:
            continue
    return result


def _exact_literal(value: object) -> object:
    try:
        return literal_runtime_value(value)
    except LossyLiteralProjectionError:
        return None


def build_work_domain_ownership(*, semantic: Any, topology: Any) -> WorkDomainOwnership:
    """Project structural multiplicity ownership into the narrow Work contract."""

    ownership: dict[str, WorkAxisOwnership] = {}
    for axis in semantic.axes:
        if axis.binding_tag is None:
            continue
        owner = (
            "work_grid"
            if axis.binding_tag.startswith("blockIdx")
            else "non_work_mapping"
        )
        ownership[axis.id] = WorkAxisOwnership(
            axis.id,
            {"kind": "whole_axis"},
            axis.extent,
            owner,
            (axis.id,),
        )
    loops = {item.id: item for item in semantic.loops}
    loops_by_region = {item.region_id: item for item in semantic.loops}
    lifted_loop_ids = {
        loop_id
        for item in topology.periodic_descriptors
        for loop_id in item.source_loop_ids
    }
    for partition in topology.persistent_partitions:
        lifted_loop_ids.update(partition.persistent_loop_ids)
        lifted_loop_ids.update(partition.sub_loop_ids)
        lifted_loop_ids.update(partition.iteration_loop_ids)
    for region in topology.regions:
        if region.kind not in {"loop", "periodic_loop"}:
            continue
        lifted_loop_ids.update(
            loops_by_region[source].id
            for source in region.source_region_ids
            if source in loops_by_region
        )
    for loop_id in sorted(lifted_loop_ids):
        if loop_id not in loops or loops[loop_id].axis_id is None:
            continue
        axis_id = loops[loop_id].axis_id
        ownership[axis_id] = WorkAxisOwnership(
            axis_id,
            {"kind": "whole_axis"},
            next(item.extent for item in semantic.axes if item.id == axis_id),
            "periodic_iteration",
            (loop_id,),
        )
    return WorkDomainOwnership(tuple(ownership[key] for key in sorted(ownership)))


def _operation_domain(
    operation: SemanticOperationFact,
    facts: Any,
    lifted_axis_ids: frozenset[str],
) -> tuple[tuple[str, ...], tuple[int | str, ...]]:
    """Return logical axes owned by Work, excluding only proved lifted axes."""

    domain = facts.domains.get(operation.domain_id)
    if domain is None:
        return (), ()
    retained = tuple(
        (axis_id, extent)
        for axis_id, extent in zip(domain.axis_ids, domain.shape, strict=True)
        if axis_id not in lifted_axis_ids
    )
    return tuple(item[0] for item in retained), tuple(item[1] for item in retained)


def _primary_dtype(operation: SemanticOperationFact, facts: Any) -> str | None:
    for kinds in (
        {"write", "read_write", "atomic"},
        {"read", "read_write", "atomic"},
    ):
        dtypes = tuple(
            facts.buffers[facts.accesses[item].buffer_id].dtype
            for item in operation.access_ids
            if facts.accesses[item].access_kind in kinds
        )
        if dtypes:
            return dtypes[0]
    for root_id in operation.value_root_ids:
        expression = facts.expressions.get(root_id)
        if expression is not None:
            return expression.dtype
    return None


def _access_footprint(
    operation: SemanticOperationFact,
    facts: Any,
    bindings: dict[str, Any],
) -> tuple[int, int, tuple[tuple[str, str, str, int], ...]] | None:
    read_bytes = 0
    write_bytes = 0
    records: list[tuple[str, str, str, int]] = []
    pending: list[tuple[Any, Any, int | None, int]] = []
    for access_id in operation.access_ids:
        access = facts.accesses[access_id]
        buffer = facts.buffers[access.buffer_id]
        selected_shape = access.region_shape or buffer.shape
        extent = _shape_product(selected_shape, bindings)
        override = getattr(facts, "buffer_shape_overrides", {}).get(buffer.id)
        if extent is None and override is not None:
            # Runtime tensor metadata may close a symbolic PrimFunc parameter
            # shape.  It is sound for a whole-buffer access, and also for an
            # access region whose dimensions are the same symbolic buffer
            # dimensions.  A genuine slice keeps its independent proof burden.
            if not access.region_shape or tuple(access.region_shape) == tuple(
                buffer.shape
            ):
                extent = prod(override)
        if extent is None and operation.kind in {"copy", "memory"}:
            # A typed transfer operation owns one logical element per point in
            # its semantic domain.  Dynamic source/destination slices (for
            # example h1-h0 at a tiled boundary) do not change that requested
            # Work count; predicates remain a separately reported ideal-bound
            # assumption.
            domain = facts.domains.get(operation.domain_id)
            if domain is not None:
                extent = _shape_product(domain.shape, bindings)
        element_bytes = _dtype_bytes(buffer.dtype)
        if element_bytes is None:
            return None
        if extent is None and operation.kind in {"copy", "memory"}:
            # A local tile's allocation is an exact peer-size witness for a
            # typed copy whose global slice contains data-dependent endpoints.
            if buffer.scope != "global":
                extent = _shape_product(buffer.shape, bindings)
        pending.append((access, buffer, extent, element_bytes))

    if operation.kind in {"copy", "memory"}:
        peer_extents = tuple(
            extent for _access, _buffer, extent, _width in pending if extent is not None
        )
        if peer_extents:
            logical_extent = max(peer_extents)
            pending = [
                (access, buffer, logical_extent if extent is None else extent, width)
                for access, buffer, extent, width in pending
            ]

    for access, buffer, extent, element_bytes in pending:
        if extent is None:
            return None
        footprint = extent * element_bytes
        if access.access_kind in {"read", "read_write", "atomic"}:
            read_bytes += footprint
        if access.access_kind in {"write", "read_write", "atomic"}:
            write_bytes += footprint
        records.append((access.access_kind, buffer.scope, buffer.dtype, footprint))
    return read_bytes, write_bytes, tuple(records)


def _expression_variable_names(expression_ids: tuple[str, ...], facts: Any) -> set[str]:
    result: set[str] = set()
    seen: set[str] = set()
    stack = list(expression_ids)
    while stack:
        expression_id = stack.pop()
        if expression_id in seen:
            continue
        seen.add(expression_id)
        expression = facts.expressions.get(expression_id)
        if expression is None:
            continue
        if expression.opcode.startswith("var:"):
            result.add(expression.opcode.removeprefix("var:"))
        stack.extend(expression.operand_ids)
    return result


class _AddressProjectionUnproved(ValueError):
    """The address map is not proved injective over its Work-owned axes."""


def _affine_work_coefficients(
    expression_id: str,
    *,
    facts: Any,
    work_variables: frozenset[str],
    seen: frozenset[str] | None = None,
) -> dict[str, Fraction] | None:
    """Return a conservative affine coefficient map over selected variables."""

    seen = seen or frozenset()
    if expression_id in seen:
        return None
    expression = facts.expressions.get(expression_id)
    if expression is None:
        return None
    next_seen = seen | {expression_id}
    opcode = expression.opcode.lower().replace("_", ".").split(".")[-1]
    if expression.literal is not None:
        return {}
    if expression.opcode.startswith("var:"):
        name = expression.opcode.removeprefix("var:")
        if expression.operand_ids:
            return _affine_work_coefficients(
                expression.operand_ids[0],
                facts=facts,
                work_variables=work_variables,
                seen=next_seen,
            )
        return {name: Fraction(1)} if name in work_variables else {}
    if not _expression_variable_names((expression_id,), facts).intersection(
        work_variables
    ):
        return {}
    if opcode == "cast" and len(expression.operand_ids) == 1:
        operand = facts.expressions.get(expression.operand_ids[0])
        if operand is None or not _proved_injective_integer_cast(
            operand.dtype, expression.dtype
        ):
            return None
        return _affine_work_coefficients(
            expression.operand_ids[0],
            facts=facts,
            work_variables=work_variables,
            seen=next_seen,
        )
    if opcode in {"add", "sub"} and len(expression.operand_ids) == 2:
        left = _affine_work_coefficients(
            expression.operand_ids[0],
            facts=facts,
            work_variables=work_variables,
            seen=next_seen,
        )
        right = _affine_work_coefficients(
            expression.operand_ids[1],
            facts=facts,
            work_variables=work_variables,
            seen=next_seen,
        )
        if left is None or right is None:
            return None
        sign = 1 if opcode == "add" else -1
        result = dict(left)
        for name, value in right.items():
            result[name] = result.get(name, Fraction(0)) + sign * value
        return {name: value for name, value in result.items() if value}
    if opcode == "mul" and len(expression.operand_ids) == 2:
        left = facts.expressions.get(expression.operand_ids[0])
        right = facts.expressions.get(expression.operand_ids[1])
        left_literal = None if left is None else _exact_literal(left.literal)
        right_literal = None if right is None else _exact_literal(right.literal)
        literal, child_id = (
            (left_literal, expression.operand_ids[1])
            if type(left_literal) in {int, float}
            else (right_literal, expression.operand_ids[0])
            if type(right_literal) in {int, float}
            else (None, "")
        )
        if literal is None:
            return None
        child = _affine_work_coefficients(
            child_id,
            facts=facts,
            work_variables=work_variables,
            seen=next_seen,
        )
        if child is None:
            return None
        scale = Fraction(literal)
        return {name: value * scale for name, value in child.items() if value * scale}
    return None


def _integer_dtype(dtype: str) -> tuple[bool, int] | None:
    match = re.fullmatch(r"(u?)int(8|16|32|64)", dtype.lower())
    if match is None:
        return None
    return match.group(1) == "u", int(match.group(2))


def _proved_injective_integer_cast(source_dtype: str, target_dtype: str) -> bool:
    """Accept only integer casts whose target represents every source value."""

    source = _integer_dtype(source_dtype)
    target = _integer_dtype(target_dtype)
    if source is None or target is None:
        return False
    source_unsigned, source_bits = source
    target_unsigned, target_bits = target
    if source_unsigned == target_unsigned:
        return target_bits >= source_bits
    if source_unsigned and not target_unsigned:
        return target_bits > source_bits
    return False


def _matrix_rank(rows: tuple[tuple[Fraction, ...], ...]) -> int:
    if not rows:
        return 0
    matrix = [list(row) for row in rows]
    rank = 0
    columns = len(matrix[0])
    for column in range(columns):
        pivot = next(
            (index for index in range(rank, len(matrix)) if matrix[index][column]),
            None,
        )
        if pivot is None:
            continue
        matrix[rank], matrix[pivot] = matrix[pivot], matrix[rank]
        pivot_value = matrix[rank][column]
        matrix[rank] = [value / pivot_value for value in matrix[rank]]
        for index, row in enumerate(matrix):
            if index == rank or not row[column]:
                continue
            factor = row[column]
            matrix[index] = [
                value - factor * pivot_item
                for value, pivot_item in zip(row, matrix[rank], strict=True)
            ]
        rank += 1
        if rank == columns:
            break
    return rank


def _injective_work_axes(
    *,
    access: Any,
    facts: Any,
    axes: dict[str, Any],
    work_axis_ids: tuple[str, ...],
) -> tuple[str, ...]:
    variable_names = _expression_variable_names(access.index_root_ids, facts)
    dependent = tuple(
        axis_id
        for axis_id in work_axis_ids
        if axis_id in access.enclosing_axis_ids and axes[axis_id].name in variable_names
    )
    if not dependent:
        return ()
    if not access.region_shape or any(item != 1 for item in access.region_shape):
        raise _AddressProjectionUnproved(
            "non-point access regions require an explicit disjointness proof"
        )
    names = tuple(axes[axis_id].name for axis_id in dependent)
    if len(names) != len(set(names)):
        raise _AddressProjectionUnproved("Work axis variable names are not unique")
    coefficients = tuple(
        _affine_work_coefficients(
            expression_id,
            facts=facts,
            work_variables=frozenset(names),
        )
        for expression_id in access.index_root_ids
    )
    if any(item is None for item in coefficients):
        raise _AddressProjectionUnproved(
            "address map is not in the proved affine subset"
        )
    rows = tuple(
        tuple(item.get(name, Fraction(0)) for name in names)
        for item in coefficients
        if item is not None
    )
    if _matrix_rank(rows) != len(names):
        raise _AddressProjectionUnproved(
            "address map is not proved injective over Work axes"
        )
    return dependent


def _projected_pointwise_footprint(
    operation: SemanticOperationFact,
    facts: Any,
    bindings: dict[str, Any],
    work_axis_ids: tuple[str, ...],
) -> tuple[int, int, tuple[tuple[str, str, str, int], ...]] | None:
    """Count logical memory requests made by pointwise Work occurrences.

    TileSight models an achievable implementation bound.  Address aliasing is
    therefore not a reason to reject otherwise well-defined Work: ordinary
    global accesses are later assigned the ideal-coalesced service policy and
    ordinary shared accesses the bank-conflict-free policy.  The amount here
    is dynamic logical traffic, not a unique-address or cache-traffic claim.
    """

    return project_logical_access_footprint(
        access_ids=operation.access_ids,
        facts=facts,
        bindings=bindings,
        work_axis_ids=work_axis_ids,
    )


def project_logical_access_footprint(
    *,
    access_ids: tuple[str, ...],
    facts: Any,
    bindings: dict[str, Any],
    work_axis_ids: tuple[str, ...],
) -> tuple[int, int, tuple[tuple[str, str, str, int], ...]] | None:
    """Project dynamic bytes for arbitrary semantic access facts.

    Access facts can be direct children of control or synchronization actions,
    rather than members of a :class:`SemanticOperationFact`.  This public
    projection keeps their accounting on the same exact source facts and Work
    axes used by ordinary pointwise operations; callers do not need to invent
    a synthetic compute operation merely to obtain a memory footprint.
    """

    axes = {item.id: item for item in facts.semantic.axes}
    read_bytes = 0
    write_bytes = 0
    records: list[tuple[str, str, str, int]] = []
    for access_id in access_ids:
        access = facts.accesses[access_id]
        buffer = facts.buffers[access.buffer_id]
        base = _shape_product(access.region_shape or buffer.shape, bindings)
        element_bytes = _dtype_bytes(buffer.dtype)
        if base is None or element_bytes is None:
            return None
        multiplier = 1
        for axis_id in work_axis_ids:
            if axis_id not in access.enclosing_axis_ids:
                continue
            axis = axes[axis_id]
            extent = _resolve_dimension(axis.extent, bindings)
            if extent is None:
                return None
            multiplier *= extent
        footprint = base * multiplier * element_bytes
        if access.access_kind in {"read", "read_write", "atomic"}:
            read_bytes += footprint
        if access.access_kind in {"write", "read_write", "atomic"}:
            write_bytes += footprint
        records.append((access.access_kind, buffer.scope, buffer.dtype, footprint))
    return read_bytes, write_bytes, tuple(records)


_STREAM_VALUE_FIELDS = frozenset(
    {
        "total_logical_bytes",
        "participating_threads",
        "semantic_access_bytes",
        "total_access_count",
        "max_accesses_per_thread",
        "coalescing_policy",
    }
)


def _unresolved_stream(
    *,
    direction: str | None,
    access_id: str,
    known: dict[str, int | str],
    reason_code: str,
) -> UnresolvedAccessStreamFact:
    unresolved = set(_STREAM_VALUE_FIELDS) - set(known)
    if direction is None:
        unresolved.add("direction")
    return UnresolvedAccessStreamFact(
        direction=direction,
        known_fields=tuple(sorted(known.items())),
        unresolved_fields=tuple(sorted(unresolved)),
        source_access_ids=(access_id,),
        reason_code=reason_code,
    )


def _access_expression_signature(facts: Any, expression_id: str | None) -> str | None:
    if expression_id is None:
        return None
    signature = getattr(facts, "expression_signature", None)
    return signature(expression_id) if callable(signature) else expression_id


def _direct_stream_groups(
    operation: SemanticOperationFact,
    facts: Any,
) -> tuple[tuple[Any, str | None, tuple[str, ...]], ...]:
    """Group provably identical semantic reads before projecting traffic.

    Repeated uses such as ``max(x[i], 0) ? x[i] : 0`` may produce two access
    facts even though an optimized implementation needs one load.  The
    achievable-bound contract counts one stream only when buffer, address,
    predicate, loop context and requested transport are structurally equal.
    """

    mutated_buffers = {
        facts.accesses[access_id].buffer_id
        for access_id in operation.access_ids
        if facts.accesses[access_id].access_kind in {"write", "read_write", "atomic"}
    }
    groups: dict[tuple[Any, ...], list[Any]] = {}
    directions: dict[tuple[Any, ...], str | None] = {}
    for access_id in operation.access_ids:
        access = facts.accesses[access_id]
        access_directions: tuple[str | None, ...] = (
            ("read", "write")
            if access.access_kind == "read_write"
            else (access.access_kind,)
            if access.access_kind in {"read", "write"}
            else (None,)
        )
        for direction in access_directions:
            # Reusing one proved-identical read is an achievable-bound CSE.
            # Writes are observable effects and reads from a buffer mutated by
            # this operation cannot be merged without a stronger order proof.
            occurrence_identity = (
                None
                if direction == "read" and access.buffer_id not in mutated_buffers
                else access.id
            )
            key = (
                direction,
                occurrence_identity,
                access.buffer_id,
                tuple(
                    _access_expression_signature(facts, item)
                    for item in access.index_root_ids
                ),
                _access_expression_signature(facts, access.predicate_expr_id),
                access.region_shape,
                access.enclosing_axis_ids,
                getattr(access, "requested_transport", None),
            )
            groups.setdefault(key, []).append(access)
            directions[key] = direction
    return tuple(
        (items[0], directions[key], tuple(item.id for item in items))
        for key, items in groups.items()
    )


def _is_direct_ldst_semantics(
    operation: SemanticOperationFact, access: Any, buffer: Any
) -> bool:
    if buffer.scope != "global":
        return False
    requested = getattr(access, "requested_transport", None)
    if requested in {"vector_ldst", "scalar_ldst"}:
        return True
    if requested is not None:
        return False
    return (
        operation.kind in {"arithmetic", "elementwise"}
        and operation.call_identity is None
        and operation.primitive_identity is None
    )


def resolve_execution_domain_fact(
    *,
    operation: SemanticOperationFact,
    facts: Any,
    parameter_bindings: JsonFields = (),
) -> ResolvedExecutionDomainFact | None:
    """Resolve thread axes that structurally dominate this operation region."""

    bindings = dict(parameter_bindings)
    axes_by_id = {axis.id: axis for axis in facts.semantic.axes}
    regions = {region.id: region for region in getattr(facts.semantic, "regions", ())}
    region_id = getattr(operation, "region_id", None)
    dominating_axis_ids: list[str] = []
    ancestry_evidence_ids: list[str] = []
    visited: set[str] = set()
    while region_id is not None:
        if region_id in visited:
            return None
        visited.add(region_id)
        region = regions.get(region_id)
        if region is None:
            return None
        ancestry_evidence_ids.append(region.id)
        if (
            getattr(region, "kind", None) == "actor"
            or getattr(region, "actor_hint", None) is not None
        ):
            # A semantic block domain is not enough to prove participation for
            # a warp-specialized actor.  That path remains unresolved until a
            # physical-overlay resolver supplies a closed proof.
            return None
        axis_id = getattr(region, "loop_axis_id", None)
        axis = axes_by_id.get(axis_id)
        if (
            axis is not None
            and getattr(axis, "kind", None) == "thread_binding"
            and getattr(axis, "binding_tag", "").startswith("threadIdx.")
        ):
            dominating_axis_ids.append(axis.id)
        region_id = getattr(region, "parent_id", None)
    axes = tuple(axes_by_id[item] for item in reversed(dominating_axis_ids))
    if not axes:
        return None
    binding_tags = tuple(axis.binding_tag for axis in axes)
    if len(binding_tags) != len(set(binding_tags)):
        return None
    extents = tuple(_resolve_dimension(axis.extent, bindings) for axis in axes)
    if any(item is None or item <= 0 for item in extents):
        return None
    return ResolvedExecutionDomainFact(
        owner_operation_id=operation.id,
        threads=prod(int(item) for item in extents),
        thread_axis_ids=tuple(axis.id for axis in axes),
        evidence_ids=tuple(
            dict.fromkeys((*ancestry_evidence_ids, *(axis.id for axis in axes)))
        ),
    )


def _prove_access_thread_distribution(
    *,
    access: Any,
    work_axis_ids: tuple[str, ...],
    axes: dict[str, Any],
    region_access_count: int,
    execution_domain: ResolvedExecutionDomainFact,
    bindings: dict[str, Any],
) -> tuple[int, int, int] | None:
    """Prove total count, participants and per-thread maximum from TIR axes.

    TileLang ``T.Parallel`` axes are distributed over the CUDA thread domain.
    Serial/reduction/vectorized axes repeat work within that distribution.  No
    numeric ownership claim is emitted when an axis kind or extent is unknown.
    """

    parallel_iterations = 1
    per_logical_worker = region_access_count
    has_parallel_distribution = False
    for axis_id in work_axis_ids:
        if axis_id not in access.enclosing_axis_ids:
            continue
        axis = axes.get(axis_id)
        extent = None if axis is None else _resolve_dimension(axis.extent, bindings)
        if extent is None or extent <= 0:
            return None
        kind = getattr(axis, "kind", "unknown")
        if kind == "parallel":
            has_parallel_distribution = True
            parallel_iterations *= extent
        elif kind in {"serial", "unrolled", "vectorized", "reduction"}:
            per_logical_worker *= extent
        else:
            return None
    if not has_parallel_distribution:
        return None
    participants = min(execution_domain.threads, parallel_iterations)
    maximum = ceil(parallel_iterations / execution_domain.threads) * per_logical_worker
    total = parallel_iterations * per_logical_worker
    return total, participants, maximum


def project_direct_access_streams(
    *,
    operation: SemanticOperationFact,
    facts: Any,
    domain_ownership: WorkDomainOwnership,
    parameter_bindings: JsonFields = (),
) -> AccessStreamProjectionSet | None:
    """Project direct global LD/ST streams from semantic facts and topology.

    The function is deliberately separate from the legacy access-footprint
    path.  It projects only the ideal-contiguous achievable-bound contract and
    returns explicit unresolved streams for predicates, symbolic extents,
    unknown dtypes, atomics, and non-LD/ST transports.
    """

    bindings = dict(parameter_bindings)
    if len(bindings) != len(parameter_bindings):
        raise ValueError("access-stream parameter bindings cannot repeat")
    execution_domain = resolve_execution_domain_fact(
        operation=operation, facts=facts, parameter_bindings=parameter_bindings
    )
    domain = facts.domains.get(operation.domain_id)
    work_axis_ids = (
        ()
        if domain is None
        else tuple(
            axis_id
            for axis_id in domain.axis_ids
            if axis_id not in domain_ownership.lifted_axis_ids
        )
    )
    axes = {item.id: item for item in facts.semantic.axes}
    streams: list[ExactAccessStreamFact | UnresolvedAccessStreamFact] = []
    evidence_ids: list[str] = [operation.id]
    if operation.domain_id is not None:
        evidence_ids.append(operation.domain_id)
    evidence_ids.extend(work_axis_ids)
    if execution_domain is not None:
        evidence_ids.extend(execution_domain.evidence_ids)
    for access_id in operation.access_ids:
        access = facts.accesses[access_id]
        buffer = facts.buffers[access.buffer_id]
        if buffer.scope != "global":
            continue
        evidence_ids.extend((access_id, buffer.id))
        if access.predicate_expr_id is not None:
            evidence_ids.append(access.predicate_expr_id)
    for access, direction, source_access_ids in _direct_stream_groups(operation, facts):
        buffer = facts.buffers[access.buffer_id]
        if buffer.scope != "global":
            continue
        width = _dtype_bytes(buffer.dtype)
        region_count = _shape_product(access.region_shape, bindings)
        distribution = (
            None
            if region_count is None or execution_domain is None
            else _prove_access_thread_distribution(
                access=access,
                work_axis_ids=work_axis_ids,
                axes=axes,
                region_access_count=region_count,
                execution_domain=execution_domain,
                bindings=bindings,
            )
        )
        count = None if distribution is None else distribution[0]
        if count == 0:
            continue
        direct_transport = _is_direct_ldst_semantics(operation, access, buffer)
        known: dict[str, int | str] = {}
        if width is not None:
            known["semantic_access_bytes"] = width
        if direct_transport:
            known["coalescing_policy"] = "ideal_contiguous"
        if direct_transport and access.predicate_expr_id is None and count is not None:
            assert distribution is not None
            _total, participants, maximum = distribution
            known.update(
                {
                    "participating_threads": participants,
                    "total_access_count": count,
                    "max_accesses_per_thread": maximum,
                }
            )
            if width is not None:
                known["total_logical_bytes"] = count * width
        reason = (
            "ACCESS_STREAM_DIRECTION_UNRESOLVED"
            if direction is None
            else "ACCESS_STREAM_TRANSPORT_NOT_DIRECT_LDST"
            if not direct_transport
            else "ACCESS_STREAM_PREDICATE_UNRESOLVED"
            if access.predicate_expr_id is not None
            else "ACCESS_STREAM_DTYPE_UNRESOLVED"
            if width is None
            else "ACCESS_STREAM_DISTRIBUTION_UNRESOLVED"
            if distribution is None
            else ""
        )
        if reason:
            unresolved = _unresolved_stream(
                direction=direction,
                access_id=source_access_ids[0],
                known=known,
                reason_code=reason,
            )
            if len(source_access_ids) > 1:
                unresolved = replace(
                    unresolved,
                    source_access_ids=source_access_ids,
                )
            streams.append(unresolved)
            continue
        assert direction is not None and width is not None and count is not None
        streams.append(
            ExactAccessStreamFact(
                direction=direction,
                total_logical_bytes=count * width,
                participating_threads=int(known["participating_threads"]),
                semantic_access_bytes=width,
                total_access_count=count,
                max_accesses_per_thread=int(known["max_accesses_per_thread"]),
                coalescing_policy="ideal_contiguous",
                source_access_ids=source_access_ids,
            )
        )
    if not streams:
        return None
    return AccessStreamProjectionSet(
        schema_version="tl.access-stream/v1",
        owner_operation_id=operation.id,
        execution_domain_threads=(
            None if execution_domain is None else execution_domain.threads
        ),
        execution_domain_evidence_ids=(
            () if execution_domain is None else execution_domain.evidence_ids
        ),
        streams=tuple(streams),
        evidence_ids=tuple(dict.fromkeys(evidence_ids)),
    )


def _expression_histogram(
    operation: SemanticOperationFact,
    facts: Any,
    *,
    roots_override: tuple[str, ...] | None = None,
    reuse_evidence: dict | None = None,
) -> tuple[tuple[str, str, str, int], ...] | None:
    from tilesight_for_tilelang.model.semantics.catalog.math_calls import math_opcode_rule
    from tilesight_for_tilelang.model.semantics.catalog.shuffle_calls import shuffle_opcode_rule

    roots = list(operation.value_root_ids)
    roots.extend(
        facts.accesses[item].value_root_id
        for item in operation.access_ids
        if facts.accesses[item].value_root_id is not None
    )
    if operation.primitive_payload is not None:
        roots.extend(
            expression_id
            for argument in operation.primitive_payload.arguments
            for expression_id in argument.value_expr_ids
        )
    if roots_override is not None:
        roots = list(roots_override)
    seen: set[str] = set()
    counts: Counter[tuple[str, str, str]] = Counter()
    values = getattr(facts, "value_index", None) or SemanticValueIndex(facts.semantic)
    if operation.id in values.unused_definition_operation_ids():
        return ()
    try:
        from tilesight_for_tilelang.model.work.expressions import build_compute_expression_graph
        graph = build_compute_expression_graph(values, operation.id, tuple(dict.fromkeys(roots)))
        owned = graph.representatives
        if reuse_evidence is not None:
            reuse_evidence.update({
                "tl.work.expression_reuse_policy": graph.policy,
                "tl.work.expression_reuse_map": graph.occurrence_to_representative,
                "tl.work.expression_reuse_assumption": "identical pure subexpressions within one operation may share computation; memory work unchanged",
            })
            members = tuple(
                {**dict(facts.expressions[eid].source.details["warp_shuffle"]),
                 "representative_expr_id": representative}
                for eid, representative in graph.occurrence_to_representative
                if "warp_shuffle" in facts.expressions[eid].source.details
            )
            if members:
                reuse_evidence["tl.work.warp_shuffle_members"] = members
    except ValueError:
        return None
    stack = list(owned)
    while stack:
        expression_id = stack.pop()
        if expression_id in seen:
            continue
        expression = facts.expressions.get(expression_id)
        if expression is None:
            return None
        seen.add(expression_id)
        stack.extend(child for child in expression.operand_ids if child in owned)
        math_rule = math_opcode_rule(expression.opcode)
        shuffle_rule = shuffle_opcode_rule(expression.opcode)
        opcode = expression.opcode.lower().replace("_", ".")
        if expression.expression_class in {"literal", "reference", "load"}:
            continue
        if expression.dtype == "handle" and any(
            token in opcode for token in ("access.ptr", "address", "pointer")
        ):
            # Pointer construction is address evidence for the access facet,
            # not scalar CUDA arithmetic.  Charging it as a handle-typed ALU
            # operation would ask TileSight for a nonexistent handle engine.
            continue
        if expression.expression_class == "unknown":
            return None
        if math_rule is not None:
            category = math_rule.category
            if reuse_evidence is not None:
                recorded = dict(reuse_evidence.get("tl.work.math_call_assumptions", ()))
                recorded[math_rule.opcode] = math_rule.cost_assumptions()
                reuse_evidence["tl.work.math_call_assumptions"] = tuple(sorted(recorded.items()))
        elif shuffle_rule is not None:
            category = "arithmetic"
            if reuse_evidence is not None:
                recorded = dict(reuse_evidence.get("tl.work.shuffle_call_assumptions", ()))
                recorded[shuffle_rule.opcode] = shuffle_rule.cost_assumptions()
                reuse_evidence["tl.work.shuffle_call_assumptions"] = tuple(sorted(recorded.items()))
        elif expression.expression_class == "cast" or opcode == "cast":
            category = "conversion"
        elif opcode in _COMPARE_OPS:
            category = "compare"
        elif opcode in _SELECT_OPS:
            category = "select_predicate"
        elif any(token in opcode for token in _SFU_TOKENS):
            category = "sfu"
        elif expression.dtype == "bool" or "bitwise" in opcode:
            category = "select_predicate"
        elif opcode in {"tl.infinity", "infinity"}:
            continue
        else:
            category = "arithmetic"
        counts[(category, opcode, expression.dtype)] += 1
    return tuple((*key, value) for key, value in sorted(counts.items()))


class TileLangSemanticInterpreter:
    """Interpret one semantic operation without changing structural topology."""

    producer_id = "tilelang.semantic_work_interpreter"
    producer_version = "1"

    def interpret(
        self,
        *,
        operation: SemanticOperationFact,
        facts: Any,
        domain_ownership: WorkDomainOwnership,
        parameter_bindings: JsonFields = (),
    ) -> InterpretedWork:
        result = self._interpret_base(
            operation=operation, facts=facts, domain_ownership=domain_ownership,
            parameter_bindings=parameter_bindings,
        )
        return self._with_execution_count(
            result, operation, facts, domain_ownership, dict(parameter_bindings)
        )

    def _with_execution_count(self, result, operation, facts, ownership, bindings):
        """Count enclosing Work loops absent from the operation's intrinsic domain.

        Primitive domains describe collective tiles; scalar domains describe
        logical loop points. Neither includes outer execution loops by magic.
        Explicit thread loops replicate scalar work, but not T.parallel tiles.
        """
        semantic = getattr(facts, "semantic", None)
        if semantic is None or result.compute.status != "complete":
            return result
        regions = {item.id: item for item in getattr(semantic, "regions", ())}
        ancestors = []
        region_id = getattr(operation, "region_id", None)
        while region_id in regions:
            region = regions[region_id]
            if region.loop_axis_id is not None:
                ancestors.append(facts.axes[region.loop_axis_id])
            region_id = region.parent_id
        domain = facts.domains.get(operation.domain_id)
        intrinsic_axes = set(() if domain is None else domain.axis_ids)
        enclosing_ids = {axis.id for axis in ancestors}
        collective = result.work.kind in {"transfer", "contraction", "reduction"} or bool(
            intrinsic_axes - enclosing_ids
        )
        base_attrs = dict(result.work.attrs)
        # Exchange executes once per participating source thread even when its
        # value is uniform or held in scalar_state and source/delta is constant.
        # Members belong to this operation's owned expression graph, so users
        # of a separately owned definition do not repeat the exchange.
        shuffle_members = base_attrs.get("tl.work.warp_shuffle_members", ())
        shuffle_thread_axes = {
            axis_id for member in shuffle_members for axis_id in dict(member)["thread_axis_ids"]
        }
        intrinsic_thread_axes = frozenset(base_attrs.get("tl.work.intrinsic_execution_axis_ids", ()))
        if base_attrs.get("tl.work.domain_kind") == "thread_collective":
            # The source scalar domain is an enclosing execution loop, not the
            # participants already counted by the collective's intrinsic Work.
            intrinsic_axes = set(intrinsic_thread_axes)
        has_parallel = any(axis.kind == "parallel" for axis in ancestors)
        referenced_axes = set()
        if hasattr(facts, "value_index"):
            referenced_axes = facts.value_index.bound_axis_ids(
                facts.value_index.operation_roots(operation.id)
            )
        thread_dependent = any(
            axis.id in referenced_axes and (axis.binding_tag or "").startswith("threadIdx")
            for axis in ancestors
        )
        lane_local = any(
            facts.buffers[facts.accesses[item].buffer_id].scope == "local"
            for item in operation.access_ids
        )
        # Scalar read-modify-write is executed by every participating lane even
        # when all operands are uniform. Tile/Parallel domains already own their
        # element multiplicity and must not be multiplied by CTA threads again.
        scalar_effect = getattr(operation, "kind", None) == "atomic" and not (
            collective or has_parallel
        )
        factors = []
        for axis in reversed(ancestors):
            binding = axis.binding_tag or ""
            is_thread = binding.startswith("threadIdx")
            if binding.startswith("blockIdx"):
                continue
            if is_thread:
                if scalar_effect and axis.id in intrinsic_axes:
                    continue
                if intrinsic_thread_axes or base_attrs.get("tl.work.domain_kind") == "thread_collective":
                    if axis.id in intrinsic_thread_axes:
                        continue
                elif collective or has_parallel or not (
                    scalar_effect or thread_dependent or lane_local or axis.id in shuffle_thread_axes
                ):
                    continue
            elif axis.id in intrinsic_axes or axis.id in ownership.lifted_axis_ids:
                continue
            extent = _resolve_dimension(axis.extent, bindings)
            if extent is None or extent < 0:
                return self._incomplete(
                    operation, facts, "symbolic", "DAG_WORK_EXECUTION_COUNT_SYMBOLIC",
                    f"execution axis {axis.id} has unresolved extent", access=result.access,
                )
            factors.append((axis.id, extent, "thread_scalar" if is_thread else "work_loop"))
        if not factors:
            return result
        multiplier = prod(item[1] for item in factors)
        work = result.work
        attrs = dict(work.attrs)
        participation_evidence = ()
        if scalar_effect:
            thread_axes = tuple(facts.axes[item[0]] for item in factors if item[2] == "thread_scalar")
            participants, domain_size, certainty, participation_evidence = _scalar_participation(
                operation, facts, thread_axes, bindings
            )
            multiplier = participants * prod(item[1] for item in factors if item[2] != "thread_scalar")
            attrs.update({
                "tl.work.participating_threads": participants,
                "tl.work.thread_domain_size": domain_size,
                "tl.work.participation_certainty": certainty,
                "tl.work.participation_evidence_ids": participation_evidence,
                "tl.work.participation_policy": "predicate_selected" if certainty == "exact" else "unresolved_predicates_all_possible_lanes",
            })
        attrs.update({
            "tl.work.base_flops": work.flops,
            "tl.work.execution_factors": tuple(factors),
            "tl.work.execution_multiplier": multiplier,
        })
        if any(item[2] == "thread_scalar" for item in factors):
            attrs["tl.work.thread_policy"] = (
                attrs["tl.work.participation_policy"] if scalar_effect
                else "explicit_thread_domain_all_active_bound"
            )
        factor_formula = (
            f"execution multiplier {multiplier}; domain factors {tuple(factors)!r}; "
            f"participation {attrs['tl.work.participation_certainty']}"
            if scalar_effect else f"execution factors {tuple(factors)!r}"
        )
        if work.kind == "pointwise":
            attrs["tl.work.logical_elements"] *= multiplier
            attrs["tl.work.operation_histogram"] = tuple(
                (key, value * multiplier) for key, value in attrs["tl.work.operation_histogram"]
            )
        elif work.kind in {"contraction", "reduction"}:
            attrs["tl.work.official_repetitions"] = multiplier
            for key in ("tl.work.reduced_elements", "tl.work.output_elements",
                        "tl.work.combine_count", "tl.work.finalize_count"):
                if key in attrs:
                    attrs[key] *= multiplier
        elif work.kind == "transfer":
            conversion = copy_conversion(attrs)
            if conversion is not None:
                attrs[COPY_CONVERSION_KEY] = replace(
                    conversion,
                    execution_multiplier=conversion.execution_multiplier * multiplier,
                ).payload()
        compute = replace(result.compute, value=replace(
            work, flops=work.flops * multiplier, bytes=work.bytes * multiplier, attrs=attrs,
        ), evidence=tuple(replace(
            item, formula=f"({item.formula}) * {factor_formula}",
            semantic_fact_ids=tuple(dict.fromkeys((*item.semantic_fact_ids, *(f[0] for f in factors), *participation_evidence))),
        ) for item in result.compute.evidence))
        access = result.access
        if access.status == "complete" and access.value is not None:
            value = access.value
            access = replace(access, value=replace(
                value, read_bytes=value.read_bytes * multiplier,
                write_bytes=value.write_bytes * multiplier,
                access_footprints=tuple(
                    (kind, scope, dtype, count * multiplier)
                    for kind, scope, dtype, count in value.access_footprints
                ),
                valid_regions=tuple(replace(item, multiplier=item.multiplier * multiplier)
                                    for item in value.valid_regions),
            ), evidence=tuple(replace(
                item, formula=f"({item.formula}) * {factor_formula}",
                semantic_fact_ids=tuple(dict.fromkeys((*item.semantic_fact_ids, *(f[0] for f in factors), *participation_evidence))),
            ) for item in access.evidence))
        return replace(result, compute=compute, access=access)

    def _interpret_base(
        self,
        *,
        operation: SemanticOperationFact,
        facts: Any,
        domain_ownership: WorkDomainOwnership,
        parameter_bindings: JsonFields = (),
    ) -> InterpretedWork:
        bindings = dict(parameter_bindings)
        if len(bindings) != len(parameter_bindings):
            raise ValueError("Work parameter bindings cannot contain duplicates")
        domain = facts.domains.get(operation.domain_id)
        partial_axes = (
            frozenset(domain.axis_ids).intersection(domain_ownership.partial_axis_ids)
            if domain is not None
            else frozenset()
        )
        if partial_axes:
            return self._incomplete(
                operation,
                facts,
                "unsupported",
                "DAG_WORK_DOMAIN_SLICE_UNSUPPORTED",
                "partial Work-domain ownership is not projected for axes "
                f"{sorted(partial_axes)}",
            )
        if operation.kind == "opaque":
            return self._incomplete(
                operation,
                facts,
                "opaque",
                "DAG_WORK_OPAQUE",
                f"opaque call {operation.call_identity or operation.primitive_identity}",
            )
        if operation.kind == "atomic":
            return self._atomic(
                operation,
                facts,
                bindings,
                domain_ownership.lifted_axis_ids,
            )
        work_kind = semantic_kind_to_work_kind(operation.kind)
        if work_kind == "transfer":
            return self._transfer(operation, facts, bindings)
        if work_kind == "contraction":
            return self._contraction(operation, facts, bindings)
        if work_kind == "reduction":
            return self._reduction(
                operation, facts, bindings, domain_ownership.lifted_axis_ids
            )
        if work_kind == "pointwise":
            return self._pointwise(
                operation, facts, bindings, domain_ownership.lifted_axis_ids
            )
        return self._incomplete(
            operation,
            facts,
            "unsupported",
            "DAG_WORK_KIND_UNSUPPORTED",
            f"no Work interpreter for semantic kind {operation.kind}",
        )

    def interpret_all(
        self,
        *,
        facts: Any,
        domain_ownership: WorkDomainOwnership,
        parameter_bindings: JsonFields = (),
    ) -> tuple[InterpretedWork, ...]:
        return tuple(
            self.interpret(
                operation=operation,
                facts=facts,
                domain_ownership=domain_ownership,
                parameter_bindings=parameter_bindings,
            )
            for operation in facts.operation_order()
        )

    def _evidence_ids(
        self, operation: SemanticOperationFact, facts: Any
    ) -> tuple[str, ...]:
        result = [operation.id]
        if operation.domain_id is not None:
            result.append(operation.domain_id)
        result.extend(operation.access_ids)
        result.extend(operation.value_root_ids)
        if operation.primitive_payload is not None:
            result.extend(
                fact_id
                for argument in operation.primitive_payload.arguments
                for fact_id in (*argument.semantic_fact_ids, *argument.value_expr_ids)
            )
        result.extend(
            facts.accesses[item].buffer_id
            for item in operation.access_ids
            if item in facts.accesses
        )
        return tuple(dict.fromkeys(result))

    def _incomplete(
        self,
        operation: SemanticOperationFact,
        facts: Any,
        status: str,
        code: str,
        message: str,
        *,
        access: WorkFacet | None = None,
    ) -> InterpretedWork:
        evidence = WorkEvidence(
            evidence_id=f"work.evidence.{_token(operation.id)}",
            operation_ids=(operation.id,),
            semantic_fact_ids=self._evidence_ids(operation, facts),
            formula=message,
            unit="unknown",
            proof_kind=status,
        )
        access = access or self._access_facet(operation, facts, {})
        return InterpretedWork(
            operation_id=operation.id,
            compute=WorkFacet(
                "compute",
                status,
                None,
                (evidence,),
                (_diagnostic(code, message),),
            ),
            access=access,
        )

    def _complete(
        self,
        operation: SemanticOperationFact,
        facts: Any,
        bindings: dict[str, Any],
        *,
        kind: str,
        flops: int,
        byte_count: int,
        attrs: dict[str, Any],
        formula: str,
        unit: str,
        access: WorkFacet | None = None,
    ) -> InterpretedWork:
        common = {
            "tl.work.schema": WORK_SCHEMA,
            "tl.work.dtype": _primary_dtype(operation, facts) or "unknown",
            "tl.work.source_operation_ids": (operation.id,),
            **attrs,
        }
        evidence = WorkEvidence(
            evidence_id=f"work.evidence.{_token(operation.id)}",
            operation_ids=(operation.id,),
            semantic_fact_ids=self._evidence_ids(operation, facts),
            formula=formula,
            unit=unit,
            proof_kind="exact",
            parameter_bindings=tuple(sorted(bindings.items())),
        )
        work = LogicalWorkSpec(
            schema_version=WORK_SCHEMA,
            kind=kind,
            flops=flops,
            bytes=byte_count,
            attrs=common,
            source_operation_ids=(operation.id,),
        )
        return InterpretedWork(
            operation_id=operation.id,
            compute=WorkFacet(
                "compute",
                "complete",
                work,
                (evidence,),
            ),
            access=access or self._access_facet(operation, facts, bindings),
        )

    def _access_facet(
        self,
        operation: SemanticOperationFact,
        facts: Any,
        bindings: dict[str, Any],
        *,
        pointwise_axis_ids: tuple[str, ...] | None = None,
    ) -> WorkFacet:
        """Project access independently of the operation's compute Work."""

        access_scopes = tuple(
            sorted(
                {
                    facts.buffers[facts.accesses[item].buffer_id].scope
                    for item in operation.access_ids
                }
            )
        )
        formula = "sum(exact semantic access footprints)"
        status = "complete"
        diagnostic: Diagnostic | None = None
        footprint = (
            _access_footprint(operation, facts, bindings)
            if pointwise_axis_ids is None
            else _projected_pointwise_footprint(
                operation, facts, bindings, pointwise_axis_ids
            )
        )
        if pointwise_axis_ids is not None:
            formula = "sum(logical access requests over Work-owned axes)"
        valid_regions = ()
        if footprint is not None and pointwise_axis_ids is None and operation.kind == "copy":
            from tilesight_for_tilelang.model.work.valid_region import project_copy_valid_regions
            valid_regions = project_copy_valid_regions(operation, facts, bindings, {
                access_id: record[3] for access_id, record in
                zip(operation.access_ids, footprint[2], strict=True)
            })
            by_id = {item.access_id: item for item in valid_regions}
            reads, writes, records = 0, 0, []
            for access_id, (kind, scope, dtype, count) in zip(operation.access_ids, footprint[2], strict=True):
                if access_id in by_id:
                    count = by_id[access_id].used_bytes
                records.append((kind, scope, dtype, count))
                if kind in {"read", "read_write", "atomic"}:
                    reads += count
                if kind in {"write", "read_write", "atomic"}:
                    writes += count
            footprint = reads, writes, tuple(records)
            if valid_regions:
                formula = "sum(copy access payloads; local requested domains unchanged)"
        if footprint is None and diagnostic is None:
            status = "symbolic"
            formula = "access footprint or dtype is unresolved"
            diagnostic = _diagnostic(
                "DAG_WORK_POINTWISE_FOOTPRINT_SYMBOLIC"
                if pointwise_axis_ids is not None
                else "DAG_WORK_ACCESS_SYMBOLIC",
                formula,
            )
        evidence = WorkEvidence(
            evidence_id=f"work.access.evidence.{_token(operation.id)}",
            operation_ids=(operation.id,),
            semantic_fact_ids=self._evidence_ids(operation, facts),
            formula=formula,
            unit="bytes_per_phase_occurrence",
            proof_kind=("approximate" if any(item.status == "approximate" for item in valid_regions)
                        else "exact") if status == "complete" else status,
            parameter_bindings=tuple(sorted(bindings.items())),
        )
        if footprint is not None:
            read_bytes, write_bytes, accesses = footprint
            projection = AccessProjectionSet(
                access_scopes=access_scopes,
                read_bytes=read_bytes,
                write_bytes=write_bytes,
                access_footprints=accesses,
                valid_regions=valid_regions,
            )
        else:
            projection = AccessProjectionSet(
                access_scopes=access_scopes,
                read_bytes=None,
                write_bytes=None,
                unproved_access_ids=operation.access_ids,
            )
        return WorkFacet(
            "access",
            status,
            projection,
            (evidence,),
            () if diagnostic is None else (diagnostic,),
        )

    def _transfer(
        self, operation: SemanticOperationFact, facts: Any, bindings: dict[str, Any]
    ) -> InterpretedWork:
        access = self._access_facet(operation, facts, bindings)
        projection = access.value
        assert isinstance(projection, AccessProjectionSet)
        if access.status != "complete":
            return self._incomplete(
                operation,
                facts,
                "symbolic",
                "DAG_WORK_TRANSFER_SYMBOLIC",
                "transfer footprint or dtype is unresolved",
                access=access,
            )
        assert projection.read_bytes is not None
        assert projection.write_bytes is not None
        read_bytes = projection.read_bytes
        write_bytes = projection.write_bytes
        transports = tuple(
            sorted(
                {
                    facts.accesses[item].requested_transport
                    for item in operation.access_ids
                    if facts.accesses[item].requested_transport is not None
                }
            )
        )
        engine = "tma" if "tma" in transports else "copy"
        conversion_attrs = {}
        reads = [facts.accesses[i] for i in operation.access_ids
                 if facts.accesses[i].access_kind == "read"]
        writes = [facts.accesses[i] for i in operation.access_ids
                  if facts.accesses[i].access_kind == "write"]
        storage_types = {copy_storage_dtype(facts.buffers[a.buffer_id].dtype)
                         for a in (*reads, *writes)}
        if reads and writes and len(storage_types) > 1:
            if operation.kind != "copy" or len(reads) != 1 or len(writes) != 1 or engine == "tma":
                return self._incomplete(
                    operation, facts, "unsupported", "DAG_WORK_COPY_CONVERSION_UNSUPPORTED",
                    "numeric copy conversion requires typed copy semantics, one source/destination and a non-TMA copy",
                    access=access,
                )
            source, destination = reads[0], writes[0]
            source_count = _shape_product(source.region_shape, bindings) if source.region_shape else None
            destination_count = _shape_product(destination.region_shape, bindings) if destination.region_shape else None
            if source_count is None or source_count != destination_count:
                return self._incomplete(
                    operation, facts, "symbolic", "DAG_WORK_COPY_CONVERSION_UNPROVED",
                    "numeric copy conversion requires proved equal source/destination element domains",
                    access=access,
                )
            conversion_attrs[COPY_CONVERSION_KEY] = CopyConversion(
                copy_storage_dtype(facts.buffers[source.buffer_id].dtype),
                copy_storage_dtype(facts.buffers[destination.buffer_id].dtype),
                destination_count, 1, (source.id, destination.id),
            ).payload()
        return self._complete(
            operation,
            facts,
            bindings,
            kind="transfer",
            flops=0,
            byte_count=max(read_bytes, write_bytes),
            attrs={
                **conversion_attrs,
                "tl.work.engine": engine,
                "tl.work.footprint_policy": (
                    "typed_copy_domain_with_peer_tile_witness"
                ),
            },
            formula="max(sum(read footprints), sum(write footprints))",
            unit="bytes_per_phase_occurrence",
            access=access,
        )

    def _contraction(
        self, operation: SemanticOperationFact, facts: Any, bindings: dict[str, Any]
    ) -> InterpretedWork:
        payload = _payload_literals(operation)
        shape = tuple(payload.get(item) for item in ("m", "n", "k"))
        if any(type(item) is not int or item <= 0 for item in shape):
            return self._incomplete(
                operation,
                facts,
                "symbolic",
                "DAG_WORK_CONTRACTION_SYMBOLIC",
                "typed contraction M/N/K are unresolved",
            )
        m, n, k = shape
        operand_dtypes = tuple(
            facts.buffers[facts.accesses[item].buffer_id].dtype
            for item in operation.access_ids
        )
        return self._complete(
            operation,
            facts,
            bindings,
            kind="contraction",
            flops=2 * m * n * k,
            byte_count=0,
            attrs={
                "tl.work.shape": shape,
                "tl.work.operand_dtypes": operand_dtypes,
                "tl.work.transpose_a": payload.get("transpose_a"),
                "tl.work.transpose_b": payload.get("transpose_b"),
                "tl.work.mma_variant": payload.get("mma_variant", "generic"),
                "tl.work.clear_accum": payload.get("clear_accum"),
            },
            formula="2*M*N*K",
            unit="flop_per_phase_occurrence",
        )

    def _pointwise(
        self,
        operation: SemanticOperationFact,
        facts: Any,
        bindings: dict[str, Any],
        lifted_axis_ids: frozenset[str],
    ) -> InterpretedWork:
        axis_ids, shape = _operation_domain(operation, facts, lifted_axis_ids)
        elements = _shape_product(shape, bindings)
        if elements is None:
            return self._incomplete(
                operation,
                facts,
                "symbolic",
                "DAG_WORK_POINTWISE_SYMBOLIC",
                "pointwise logical domain is unresolved",
            )
        reuse_evidence = {}
        histogram = _expression_histogram(operation, facts, reuse_evidence=reuse_evidence)
        if histogram is None:
            return self._incomplete(
                operation,
                facts,
                "unsupported",
                "DAG_WORK_EXPRESSION_UNSUPPORTED",
                "pointwise expression DAG contains an unknown node",
            )
        if not histogram and any(
            facts.accesses[item].access_kind in {"write", "read_write", "atomic"}
            for item in operation.access_ids
        ):
            histogram = (
                (
                    "assignment",
                    "fill" if operation.kind == "fill" else "store",
                    _primary_dtype(operation, facts) or "unknown",
                    1,
                ),
            )
        totals: Counter[str] = Counter()
        for category, _opcode, _dtype, count in histogram:
            totals[category] += count * elements
        access = self._access_facet(
            operation, facts, bindings, pointwise_axis_ids=axis_ids
        )
        projection = access.value
        assert isinstance(projection, AccessProjectionSet)
        operation_count = sum(totals.values()) - totals.get("assignment", 0)
        return self._complete(
            operation,
            facts,
            bindings,
            kind="pointwise",
            flops=operation_count,
            byte_count=0,
            attrs={
                "tl.work.domain_shape": shape,
                "tl.work.logical_elements": elements,
                "tl.work.expression_signature": histogram,
                "tl.work.operation_histogram": tuple(sorted(totals.items())),
                "tl.work.has_sfu": totals.get("sfu", 0) > 0,
                **reuse_evidence,
            },
            formula="typed expression histogram * logical output domain",
            unit="ops_per_phase_occurrence",
            access=access,
        )

    def _atomic(
        self,
        operation: SemanticOperationFact,
        facts: Any,
        bindings: dict[str, Any],
        lifted_axis_ids: frozenset[str],
    ) -> InterpretedWork:
        """Project a registered atomic as ideal semantic work.

        TileSight has no atomic-contention model.  The source-only contract
        therefore records one CUDA issue-equivalent operation per logical
        element and lets the ordinary access facet account for any explicit
        memory footprint.  Contention and serialization are intentionally not
        inferred from Python/TIR.
        """

        axis_ids, shape = _operation_domain(operation, facts, lifted_axis_ids)
        elements = _shape_product(shape, bindings)
        if elements is None:
            return self._incomplete(
                operation,
                facts,
                "symbolic",
                "DAG_WORK_ATOMIC_SYMBOLIC",
                "atomic logical domain is unresolved",
            )
        dtype = _primary_dtype(operation, facts) or "int32"
        # The call owns its argument computations; a surrounding Bind must
        # neither repeat them nor make them disappear when it stops at this call.
        argument_roots = tuple(
            child
            for root in operation.value_root_ids
            for child in facts.expressions[root].operand_ids
        )
        if operation.primitive_payload is not None:
            argument_roots += tuple(
                root
                for argument in operation.primitive_payload.arguments
                for root in argument.value_expr_ids
            )
        reuse_evidence = {}
        arguments = (
            _expression_histogram(operation, facts, roots_override=argument_roots,
                                  reuse_evidence=reuse_evidence)
            if argument_roots
            else ()
        )
        if arguments is None:
            return self._incomplete(
                operation,
                facts,
                "unsupported",
                "DAG_WORK_ATOMIC_ARGUMENT_UNSUPPORTED",
                "atomic argument computation is unresolved",
            )
        signature = (("arithmetic", "atomic_add_ideal", dtype, 1), *arguments)
        totals: Counter[str] = Counter()
        for category, _opcode, _dtype, count in signature:
            totals[category] += count * elements
        access = self._access_facet(
            operation,
            facts,
            bindings,
            pointwise_axis_ids=axis_ids,
        )
        return self._complete(
            operation,
            facts,
            bindings,
            kind="pointwise",
            flops=sum(totals.values()),
            byte_count=0,
            attrs={
                "tl.work.domain_shape": shape,
                "tl.work.logical_elements": elements,
                "tl.work.expression_signature": signature,
                "tl.work.operation_histogram": tuple(sorted(totals.items())),
                "tl.work.has_sfu": bool(totals.get("sfu")),
                "tl.work.assumption": "ideal_atomic_without_contention",
                **reuse_evidence,
            },
            formula="(ideal atomic issue + owned argument computation) * logical domain",
            unit="ops_per_phase_occurrence",
            access=access,
        )

    def _reduction(
        self,
        operation: SemanticOperationFact,
        facts: Any,
        bindings: dict[str, Any],
        lifted_axis_ids: frozenset[str],
    ) -> InterpretedWork:
        payload = _payload_literals(operation)
        _axis_ids, shape = _operation_domain(operation, facts, lifted_axis_ids)
        primitive = operation.primitive_identity or ""
        intrinsic_execution_axes = ()
        if not shape and primitive == "tl.tileop.cumsum":
            for access_id in operation.access_ids:
                access = facts.accesses[access_id]
                if access.access_kind in {"read", "read_write"}:
                    buffer = facts.buffers[access.buffer_id]
                    shape = access.region_shape or buffer.shape
                    break
        if primitive == "tirx.tvm_thread_allreduce":
            from tilesight_for_tilelang.model.lowering.thread_collective import thread_reduction_axes

            try:
                intrinsic_execution_axes = thread_reduction_axes(operation, facts)
                extents = tuple(_resolve_dimension(facts.axes[a].extent, bindings)
                                for a in intrinsic_execution_axes)
                if any(e is None or e <= 0 for e in extents):
                    raise ValueError("thread reduction participant extent is unresolved")
                shape = (prod(extents),)
            except (ValueError, LossyLiteralProjectionError) as error:
                return self._incomplete(
                    operation, facts, "unsupported", "DAG_WORK_THREAD_REDUCTION_UNRESOLVED",
                    str(error),
                )
        total = _shape_product(shape, bindings)
        axis = payload.get("dimension")
        if axis is None and primitive == "tl.tileop.cumsum":
            axis = payload.get("arg2")
        if axis is None and primitive == "tirx.tvm_thread_allreduce":
            axis = 0
        if total is None or type(axis) is not int or axis < 0 or axis >= len(shape):
            return self._incomplete(
                operation,
                facts,
                "symbolic",
                "DAG_WORK_REDUCTION_SYMBOLIC",
                "reduction domain or axis is unresolved",
            )
        reduced_extent = _resolve_dimension(shape[axis], bindings)
        if reduced_extent is None or reduced_extent <= 0:
            return self._incomplete(
                operation,
                facts,
                "symbolic",
                "DAG_WORK_REDUCTION_SYMBOLIC",
                "reduction extent is unresolved",
            )
        output_elements = total // reduced_extent
        combine_count = output_elements * max(reduced_extent - 1, 0)
        reducer = payload.get("reducer")
        if reducer is None and primitive == "tl.tileop.cumsum":
            reducer = "sum"
        if type(reducer) is not str or not reducer or (
            primitive == "tirx.tvm_thread_allreduce" and reducer not in {"sum", "min", "max"}
        ):
            return self._incomplete(
                operation,
                facts,
                "unsupported",
                "DAG_WORK_REDUCER_UNSUPPORTED",
                "typed reduction kind is missing",
            )
        return self._complete(
            operation,
            facts,
            bindings,
            kind="reduction",
            flops=combine_count,
            byte_count=0,
            attrs={
                "tl.work.domain_shape": shape,
                "tl.work.reduction_axis": axis,
                "tl.work.reduced_elements": total,
                "tl.work.output_elements": output_elements,
                "tl.work.combine_count": combine_count,
                "tl.work.finalize_count": output_elements,
                "tl.work.reduction_kind": reducer,
                "tl.work.clear": payload.get("clear"),
                **({"tl.work.domain_kind": "thread_collective"}
                   if primitive == "tirx.tvm_thread_allreduce" else {}),
                **({"tl.work.intrinsic_execution_axis_ids": intrinsic_execution_axes}
                   if intrinsic_execution_axes else {}),
            },
            formula="output_elements * (reduced_extent - 1)",
            unit="combine_ops_per_phase_occurrence",
        )


def project_phase_work(
    *, topology: Any, interpreted: tuple[InterpretedWork, ...]
) -> tuple[dict[str, LogicalWorkSpec], tuple[Diagnostic, ...]]:
    """Project operation Work onto phases; guarded alternatives count once."""

    by_operation = {item.operation_id: item for item in interpreted}
    result: dict[str, LogicalWorkSpec] = {}
    diagnostics: list[Diagnostic] = []
    for phase in topology.phases:
        members = tuple(by_operation.get(item) for item in phase.operation_ids)
        if any(item is None or item.status != "complete" for item in members):
            diagnostics.append(
                _diagnostic(
                    "DAG_PHASE_WORK_INCOMPLETE",
                    f"phase {phase.phase_id} contains incomplete operation Work",
                )
            )
            continue
        works = tuple(item.work for item in members if item is not None)
        if not works or any(item is None for item in works):
            continue
        first = works[0]
        assert first is not None

        def comparable(work: LogicalWorkSpec) -> LogicalWorkSpec:
            attrs = dict(work.attrs)
            attrs["tl.work.source_operation_ids"] = ("operation",)
            return replace(work, attrs=attrs, source_operation_ids=("operation",))

        canonical_first = comparable(first)
        if any(
            comparable(item) != canonical_first
            for item in works[1:]
            if item is not None
        ):
            diagnostics.append(
                _diagnostic(
                    "DAG_GUARDED_WORK_MISMATCH",
                    f"phase {phase.phase_id} alternatives have different Work",
                )
            )
            continue
        attrs = dict(first.attrs)
        attrs["tl.work.source_operation_ids"] = phase.operation_ids
        result[phase.phase_id] = replace(
            first, attrs=attrs, source_operation_ids=phase.operation_ids
        )
    return result, tuple(diagnostics)


def project_phase_work_projections(
    *,
    topology: Any,
    interpreted: tuple[InterpretedWork, ...],
    phase_work: dict[str, LogicalWorkSpec],
) -> dict[str, PhaseWorkProjection]:
    """Carry facet values and evidence into the phase/component boundary."""

    by_operation = {item.operation_id: item for item in interpreted}
    result: dict[str, PhaseWorkProjection] = {}
    for phase in topology.phases:
        members = tuple(by_operation.get(item) for item in phase.operation_ids)
        if (
            phase.phase_id not in phase_work
            or not members
            or any(item is None for item in members)
        ):
            continue
        result[phase.phase_id] = PhaseWorkProjection(
            phase_id=phase.phase_id,
            work=phase_work[phase.phase_id],
            alternatives=tuple(item for item in members if item is not None),
        )
    return result


def _has_multiplicity_work(work: LogicalWorkSpec) -> bool:
    if work.kind == "pointwise":
        return dict(work.attrs).get("tl.work.logical_elements", 0) != 0
    return work.flops + work.bytes != 0


def build_work_multiplicity(
    *,
    semantic: Any,
    topology: Any,
    interpreted: tuple[InterpretedWork, ...],
    base: MultiplicityLedger,
) -> MultiplicityLedger:
    """Close the ledger over Work, periodic, boundary, and grid factors."""

    operations = {item.id: item for item in semantic.operations}
    axes = {item.id: item for item in semantic.axes}
    lifted_axis_ids = build_work_domain_ownership(
        semantic=semantic, topology=topology
    ).lifted_axis_ids

    def mirror(
        target_path: str, value: int | str, source_fact_ids: tuple[str, ...]
    ) -> MultiplicityMirror:
        return MultiplicityMirror(target_path, value, source_fact_ids)

    entries = list(base.entries)
    for item in interpreted:
        if item.status != "complete" or item.work is None:
            continue
        if not _has_multiplicity_work(item.work):
            continue
        operation = operations[item.operation_id]
        if operation.domain_id is None:
            continue
        domain = next(
            item for item in semantic.domains if item.id == operation.domain_id
        )
        work_factors = tuple(
            (index, axis_id, extent)
            for index, (axis_id, extent) in enumerate(
                zip(domain.axis_ids, domain.shape, strict=True)
            )
            if axis_id not in lifted_axis_ids and extent != 0
        )
        for index, axis_id, extent in work_factors:
            entries.append(
                MultiplicityLedgerEntry(
                    entry_id=f"work.factor.{_token(operation.id)}.{index}",
                    axis_fact_id=axis_id,
                    slice_spec={
                        "operation_id": operation.id,
                        "domain_id": domain.id,
                        "dimension": index,
                        "formula_factor": axes[axis_id].name,
                    },
                    extent=extent,
                    applied_multiplier_owner="work",
                    representational_mirrors=(
                        mirror(
                            f"work.{_token(operation.id)}.domain.{index}",
                            extent,
                            (operation.id, domain.id, axis_id),
                        ),
                    ),
                    proof_evidence_ids=(item.evidence.evidence_id,),
                )
            )
        if not work_factors and _has_multiplicity_work(item.work):
            entries.append(
                MultiplicityLedgerEntry(
                    entry_id=f"work.factor.{_token(operation.id)}.identity",
                    axis_fact_id=operation.id,
                    slice_spec={
                        "operation_id": operation.id,
                        "domain_id": domain.id,
                        "identity": True,
                    },
                    extent=1,
                    applied_multiplier_owner="work",
                    representational_mirrors=(
                        mirror(
                            f"work.{_token(operation.id)}.identity",
                            1,
                            (operation.id, domain.id),
                        ),
                    ),
                    proof_evidence_ids=(item.evidence.evidence_id,),
                )
            )

    loops = {item.id: item for item in semantic.loops}
    if topology.persistent_work_unit_classes:
        descriptor_by_region = {
            item.region_id: item for item in topology.periodic_descriptors
        }
        for work_class in topology.persistent_work_unit_classes:
            proof = work_class.evidence_ids
            class_slice = {"work_class_id": work_class.class_id}
            entries.append(
                MultiplicityLedgerEntry(
                    entry_id=f"persistent.class.{work_class.class_index}.work_grid",
                    axis_fact_id=work_class.class_id,
                    slice_spec={**class_slice, "factor": "outer_assignment"},
                    extent=work_class.outer_assignment_multiplicity,
                    applied_multiplier_owner="work_grid",
                    representational_mirrors=(
                        mirror(
                            f"persistent.{work_class.class_id}.outer_assignment",
                            work_class.outer_assignment_multiplicity,
                            proof,
                        ),
                    ),
                    proof_evidence_ids=proof,
                )
            )
            iteration_loop_id = work_class.source_actor_loop_ids[-1]
            iteration_axis = (
                loops[iteration_loop_id].axis_id
                if iteration_loop_id in loops
                and loops[iteration_loop_id].axis_id is not None
                else iteration_loop_id
            )
            for segment, count, region_id, owner in (
                (
                    "first",
                    work_class.first_iteration_count,
                    work_class.first_region_id,
                    "predicate",
                ),
                (
                    "middle",
                    work_class.steady_middle_count,
                    work_class.middle_region_id,
                    "periodic_iteration",
                ),
                (
                    "last",
                    work_class.last_iteration_count,
                    work_class.last_region_id,
                    "predicate",
                ),
                (
                    "finalize",
                    work_class.drain_finalize_count,
                    work_class.finalize_region_id,
                    "predicate",
                ),
            ):
                if count == 0:
                    continue
                mirrors = [
                    mirror(
                        f"persistent.{work_class.class_id}.{segment}.count",
                        count,
                        proof,
                    )
                ]
                if segment == "middle":
                    descriptor = descriptor_by_region[region_id]
                    mirrors.extend(
                        (
                            mirror(
                                f"tilesight.periodic.{descriptor.descriptor_id}.iterations",
                                descriptor.iteration_semantics,
                                descriptor.partition_evidence_ids,
                            ),
                            mirror(
                                f"tilesight.region.{descriptor.region_id}.trip_count",
                                next(
                                    item.trip_count
                                    for item in topology.regions
                                    if item.region_id == descriptor.region_id
                                ),
                                descriptor.boundary_evidence_ids,
                            ),
                        )
                    )
                entries.append(
                    MultiplicityLedgerEntry(
                        entry_id=(
                            f"persistent.class.{work_class.class_index}.{segment}"
                        ),
                        axis_fact_id=iteration_axis,
                        slice_spec={**class_slice, "segment": segment},
                        extent=count,
                        applied_multiplier_owner=owner,
                        representational_mirrors=tuple(mirrors),
                        proof_evidence_ids=proof,
                    )
                )
    else:
        periodic_region_ids = {item.region_id for item in topology.periodic_descriptors}
        for descriptor in topology.periodic_descriptors:
            source_loop = loops[descriptor.source_loop_ids[-1]]
            entries.append(
                MultiplicityLedgerEntry(
                    entry_id=f"periodic.factor.{_token(descriptor.descriptor_id)}",
                    axis_fact_id=source_loop.axis_id or source_loop.id,
                    slice_spec={"periodic_descriptor_id": descriptor.descriptor_id},
                    extent=descriptor.iteration_semantics,
                    applied_multiplier_owner="periodic_iteration",
                    representational_mirrors=(
                        mirror(
                            f"tilesight.periodic.{descriptor.descriptor_id}.iterations",
                            descriptor.iteration_semantics,
                            descriptor.partition_evidence_ids,
                        ),
                        mirror(
                            f"tilesight.region.{descriptor.region_id}.trip_count",
                            next(
                                item.trip_count
                                for item in topology.regions
                                if item.region_id == descriptor.region_id
                            ),
                            descriptor.boundary_evidence_ids,
                        ),
                    ),
                    proof_evidence_ids=descriptor.partition_evidence_ids,
                )
            )
        for region in topology.regions:
            if (
                region.kind not in {"loop", "periodic_loop"}
                or region.region_id in periodic_region_ids
                or region.trip_count is None
            ):
                continue
            entries.append(
                MultiplicityLedgerEntry(
                    entry_id=f"region.factor.{_token(region.region_id)}",
                    axis_fact_id=region.source_region_ids[0],
                    slice_spec={"region_id": region.region_id},
                    extent=region.trip_count,
                    applied_multiplier_owner="periodic_iteration",
                    representational_mirrors=(
                        mirror(
                            f"tilesight.region.{region.region_id}.trip_count",
                            region.trip_count,
                            region.evidence_ids,
                        ),
                    ),
                    proof_evidence_ids=region.evidence_ids,
                )
            )
    return MultiplicityLedger(tuple(entries))


def validate_work_multiplicity(
    *,
    semantic: Any,
    topology: Any,
    interpreted: tuple[InterpretedWork, ...],
    ledger: MultiplicityLedger,
) -> tuple[str, ...]:
    """Return missing frozen multiplicity mirrors without guessing ownership."""

    mirrors = {
        mirror.target_path
        for item in ledger.entries
        for mirror in item.representational_mirrors
    }
    required: set[str] = set()
    for descriptor in topology.periodic_descriptors:
        required.add(f"tilesight.periodic.{descriptor.descriptor_id}.iterations")
        required.add(f"tilesight.region.{descriptor.region_id}.trip_count")
    for work_class in topology.persistent_work_unit_classes:
        required.update(
            {
                f"persistent.{work_class.class_id}.outer_assignment",
                f"persistent.{work_class.class_id}.first.count",
                f"persistent.{work_class.class_id}.finalize.count",
            }
        )
        if work_class.steady_middle_count:
            required.add(f"persistent.{work_class.class_id}.middle.count")
        if work_class.last_iteration_count:
            required.add(f"persistent.{work_class.class_id}.last.count")
    periodic_regions = {item.region_id for item in topology.periodic_descriptors}
    if not topology.persistent_work_unit_classes:
        required.update(
            f"tilesight.region.{item.region_id}.trip_count"
            for item in topology.regions
            if item.kind in {"loop", "periodic_loop"}
            and item.region_id not in periodic_regions
            and item.trip_count is not None
        )
    actual_targets: dict[str, int | str] = {}
    expected_bindings: dict[str, tuple[str, str, tuple[tuple[str, Any], ...]]] = {}

    def target(
        path: str,
        value: int | str,
        *,
        axis_fact_id: str,
        owner: str,
        slice_fields: dict[str, Any],
    ) -> None:
        actual_targets[path] = value
        expected_bindings[path] = (
            axis_fact_id,
            owner,
            tuple(sorted(slice_fields.items())),
        )

    lifted = build_work_domain_ownership(
        semantic=semantic, topology=topology
    ).lifted_axis_ids
    domains = {item.id: item for item in semantic.domains}
    operations = {item.id: item for item in semantic.operations}
    axes = {item.id: item for item in semantic.axes}
    loops = {item.id: item for item in semantic.loops}
    for item in interpreted:
        if item.status != "complete" or item.work is None:
            continue
        if not _has_multiplicity_work(item.work):
            continue
        operation = operations[item.operation_id]
        domain = domains.get(operation.domain_id)
        if domain is None:
            continue
        factors = tuple(
            (index, axis_id, extent)
            for index, (axis_id, extent) in enumerate(
                zip(domain.axis_ids, domain.shape, strict=True)
            )
            if axis_id not in lifted and extent != 0
        )
        for index, axis_id, extent in factors:
            target(
                f"work.{_token(operation.id)}.domain.{index}",
                extent,
                axis_fact_id=axis_id,
                owner="work",
                slice_fields={
                    "operation_id": operation.id,
                    "domain_id": domain.id,
                    "dimension": index,
                    "formula_factor": axes[axis_id].name,
                },
            )
        if not factors:
            target(
                f"work.{_token(operation.id)}.identity",
                1,
                axis_fact_id=operation.id,
                owner="work",
                slice_fields={
                    "operation_id": operation.id,
                    "domain_id": domain.id,
                    "identity": True,
                },
            )
    regions = {item.region_id: item for item in topology.regions}
    persistent_by_middle = {
        item.middle_region_id: item
        for item in topology.persistent_work_unit_classes
        if item.steady_middle_count
    }
    for descriptor in topology.periodic_descriptors:
        work_class = persistent_by_middle.get(descriptor.region_id)
        if work_class is None:
            source_loop = loops[descriptor.source_loop_ids[-1]]
            axis_fact_id = source_loop.axis_id or source_loop.id
            slice_fields = {"periodic_descriptor_id": descriptor.descriptor_id}
        else:
            iteration_loop_id = work_class.source_actor_loop_ids[-1]
            source_loop = loops.get(iteration_loop_id)
            axis_fact_id = (
                source_loop.axis_id
                if source_loop is not None and source_loop.axis_id is not None
                else iteration_loop_id
            )
            slice_fields = {
                "work_class_id": work_class.class_id,
                "segment": "middle",
            }
        target(
            f"tilesight.periodic.{descriptor.descriptor_id}.iterations",
            descriptor.iteration_semantics,
            axis_fact_id=axis_fact_id,
            owner="periodic_iteration",
            slice_fields=slice_fields,
        )
        target(
            f"tilesight.region.{descriptor.region_id}.trip_count",
            regions[descriptor.region_id].trip_count,
            axis_fact_id=axis_fact_id,
            owner="periodic_iteration",
            slice_fields=slice_fields,
        )
    for region in topology.regions:
        if region.trip_count is not None:
            path = f"tilesight.region.{region.region_id}.trip_count"
            if path not in actual_targets:
                actual_targets[path] = region.trip_count
            if (
                not topology.persistent_work_unit_classes
                and region.kind in {"loop", "periodic_loop"}
                and region.region_id not in periodic_regions
            ):
                target(
                    path,
                    region.trip_count,
                    axis_fact_id=region.source_region_ids[0],
                    owner="periodic_iteration",
                    slice_fields={"region_id": region.region_id},
                )
    for work_class in topology.persistent_work_unit_classes:
        target(
            f"persistent.{work_class.class_id}.outer_assignment",
            work_class.outer_assignment_multiplicity,
            axis_fact_id=work_class.class_id,
            owner="work_grid",
            slice_fields={
                "work_class_id": work_class.class_id,
                "factor": "outer_assignment",
            },
        )
        iteration_loop_id = work_class.source_actor_loop_ids[-1]
        iteration_loop = loops.get(iteration_loop_id)
        iteration_axis = (
            iteration_loop.axis_id
            if iteration_loop is not None and iteration_loop.axis_id is not None
            else iteration_loop_id
        )
        for segment, count in (
            ("first", work_class.first_iteration_count),
            ("middle", work_class.steady_middle_count),
            ("last", work_class.last_iteration_count),
            ("finalize", work_class.drain_finalize_count),
        ):
            if count:
                target(
                    f"persistent.{work_class.class_id}.{segment}.count",
                    count,
                    axis_fact_id=iteration_axis,
                    owner=(
                        "periodic_iteration" if segment == "middle" else "predicate"
                    ),
                    slice_fields={
                        "work_class_id": work_class.class_id,
                        "segment": segment,
                    },
                )
    if semantic.launch is not None:
        launch = semantic.launch
        dimension = {"x": 0, "y": 1, "z": 2}
        for axis in semantic.axes:
            if axis.binding_tag is None:
                continue
            token = _token(axis.id)
            suffix = axis.binding_tag.rsplit(".", 1)[-1]
            if suffix not in dimension:
                continue
            if axis.binding_tag.startswith("blockIdx."):
                target(
                    f"launch.{axis.binding_tag}.{token}",
                    launch.grid[dimension[suffix]],
                    axis_fact_id=axis.id,
                    owner="work_grid",
                    slice_fields={"binding_tag": axis.binding_tag},
                )
            elif axis.binding_tag.startswith("threadIdx."):
                target(
                    f"nonwork.thread_mapping.{token}",
                    launch.block[dimension[suffix]],
                    axis_fact_id=axis.id,
                    owner="non_work_mapping",
                    slice_fields={"binding_tag": axis.binding_tag},
                )
    required.update(expected_bindings)
    errors = [
        f"missing multiplicity mirror {item}" for item in sorted(required - mirrors)
    ]
    externally_typed_prefixes = (
        "work.",
        "tilesight.periodic.",
        "tilesight.region.",
        "persistent.",
        "launch.",
        "nonwork.thread_mapping.",
    )
    for entry in ledger.entries:
        for mirror in entry.representational_mirrors:
            actual = actual_targets.get(mirror.target_path)
            if actual is None:
                if mirror.target_path.startswith(externally_typed_prefixes):
                    errors.append(
                        f"multiplicity mirror {mirror.target_path} has no target"
                    )
                continue
            if mirror.value != actual or entry.extent != actual:
                errors.append(
                    f"multiplicity mirror {mirror.target_path} disagrees: "
                    f"ledger={entry.extent}, witness={mirror.value}, actual={actual}"
                )
            expected_binding = expected_bindings.get(mirror.target_path)
            if expected_binding is None:
                continue
            expected_axis, expected_owner, expected_slice = expected_binding
            entry_slice = dict(entry.slice_spec)
            if (
                entry.axis_fact_id != expected_axis
                or entry.applied_multiplier_owner != expected_owner
                or any(entry_slice.get(key) != value for key, value in expected_slice)
            ):
                errors.append(
                    f"multiplicity mirror {mirror.target_path} has wrong owner binding"
                )
    by_operation: dict[str, list[MultiplicityLedgerEntry]] = {}
    for entry in ledger.entries:
        operation_id = dict(entry.slice_spec).get("operation_id")
        if type(operation_id) is str:
            by_operation.setdefault(operation_id, []).append(entry)
    for item in interpreted:
        if item.status != "complete" or item.work is None:
            continue
        operation = operations[item.operation_id]
        domain = domains.get(operation.domain_id)
        if domain is None:
            continue
        expected = tuple(
            (axis_id, extent)
            for axis_id, extent in zip(domain.axis_ids, domain.shape, strict=True)
            if axis_id not in lifted and extent != 0
        )
        observed = by_operation.get(operation.id, [])
        if any(item.applied_multiplier_owner != "work" for item in observed):
            errors.append(f"operation {operation.id} Work factors have wrong owner")
            continue
        observed_axes = tuple(
            entry.axis_fact_id
            for entry in observed
            if not dict(entry.slice_spec).get("identity")
        )
        if observed_axes != tuple(axis_id for axis_id, _extent in expected):
            errors.append(f"operation {operation.id} Work factors are not exhaustive")
            continue
        extents = tuple(
            entry.extent for entry in observed if entry.axis_fact_id in observed_axes
        )
        if any(type(extent) is not int for extent in extents):
            errors.append(f"operation {operation.id} has symbolic applied Work factors")
            continue
        logical_elements = prod(extents) if extents else 1
        attrs = dict(item.work.attrs)
        if item.work.kind == "contraction" and item.work.flops != 2 * logical_elements:
            errors.append(
                f"operation {operation.id} contraction factors disagree with FLOPs"
            )
        elif item.work.kind == "pointwise":
            if (
                attrs.get("tl.work.logical_elements") != logical_elements
                or item.work.bytes != 0
            ):
                errors.append(f"operation {operation.id} pointwise factors disagree")
        elif (
            item.work.kind == "reduction"
            and attrs.get("tl.work.reduced_elements") != logical_elements
        ):
            errors.append(f"operation {operation.id} reduction factors disagree")
        elif item.work.kind == "transfer":
            projection = item.access.value
            if item.access.status != "complete" or not isinstance(
                projection, AccessProjectionSet
            ):
                errors.append(f"operation {operation.id} transfer access is incomplete")
                continue
            footprints = projection.access_footprints
            read_bytes = sum(
                record[3]
                for record in footprints
                if record[0] in {"read", "read_write", "atomic"}
            )
            write_bytes = sum(
                record[3]
                for record in footprints
                if record[0] in {"write", "read_write", "atomic"}
            )
            if (
                projection.read_bytes != read_bytes
                or projection.write_bytes != write_bytes
                or item.work.bytes != max(read_bytes, write_bytes)
            ):
                errors.append(f"operation {operation.id} transfer factors disagree")
            conversion = copy_conversion(attrs)
            if conversion is not None:
                src_width = _dtype_bytes(conversion.source_dtype)
                dst_width = _dtype_bytes(conversion.destination_dtype)
                if (src_width is None or dst_width is None
                    or read_bytes != conversion.logical_elements * src_width
                    or write_bytes != conversion.logical_elements * dst_width
                    or attrs.get("tl.work.official_repetitions", 1) != 1):
                    errors.append(f"operation {operation.id} conversion factors disagree")
    return tuple(errors)


__all__ = [
    "WORK_SCHEMA",
    "TileLangSemanticInterpreter",
    "build_work_domain_ownership",
    "build_work_multiplicity",
    "project_logical_access_footprint",
    "project_phase_work",
    "project_phase_work_projections",
    "validate_work_multiplicity",
]
