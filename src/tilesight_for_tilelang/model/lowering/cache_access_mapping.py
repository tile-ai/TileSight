"""Prove local matrix views without discarding global address coordinates.

This is a cache adapter contract, not a reshape engine or a new scheduler.
Copy source, destination, and contraction operand each retain their original
access IDs and coordinates, even when the local matrix view has fewer axes.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from itertools import combinations
from typing import Any, Literal


@dataclass(frozen=True)
class LocalMatrixView:
    access_id: str
    shape: tuple[int | str, ...]
    index_root_ids: tuple[str, ...]
    matrix_dimensions: tuple[int, ...]
    outer_dimensions: tuple[int, ...]


@dataclass(frozen=True)
class CopyOperandMapping:
    status: Literal["proved", "unresolved", "contradiction"]
    reason: str
    copy_operation_id: str | None = None
    source: LocalMatrixView | None = None
    destination: LocalMatrixView | None = None
    operand: LocalMatrixView | None = None
    evidence_ids: tuple[str, ...] = ()
    assumptions: tuple[str, ...] = ()


def _argument_access(operation: Any, name: str) -> str | None:
    payload = operation.primitive_payload
    if payload is None:
        return None
    matches = [item for item in payload.arguments if item.name == name]
    if len(matches) != 1 or len(matches[0].semantic_fact_ids) != 1:
        return None
    return matches[0].semantic_fact_ids[0]


def _local_view(access: Any, expected: tuple[int, int]):
    shape = tuple(access.region_shape)
    if any(type(n) is not int or n <= 0 for n in shape):
        return None, "unresolved", "access shape is not positive and concrete"
    matches = [
        dims for dims in combinations(range(len(shape)), 2)
        if tuple(shape[i] for i in dims) == expected
        and all(shape[i] == 1 for i in range(len(shape)) if i not in dims)
    ]
    if not matches:
        return None, "contradiction", "access tile differs from contraction matrix tile"
    if len(matches) != 1:
        return None, "unresolved", "local matrix dimension mapping is ambiguous"
    dims = matches[0]
    return LocalMatrixView(
        access.id, shape, access.index_root_ids, dims,
        tuple(i for i in range(len(shape)) if i not in dims),
    ), "proved", "unique ordered local matrix view"


def _expression_key(root: str, expressions: Mapping[str, Any], active=frozenset()):
    if root in active or root not in expressions:
        return None
    expr = expressions[root]
    # Equal literals need not have the same occurrence ID. Variables preserve
    # definition identity when available, not just their spelling.
    children = tuple(_expression_key(i, expressions, active | {root}) for i in expr.operand_ids)
    if any(child is None for child in children):
        return None
    return (expr.opcode, expr.literal, getattr(expr, "definition_id", None), children)


def _coordinate_relation(lhs: str, rhs: str, expressions: Mapping[str, Any]) -> str:
    left = _expression_key(lhs, expressions)
    right = _expression_key(rhs, expressions)
    if left is not None and left == right:
        return "equal"
    a, b = expressions.get(lhs), expressions.get(rhs)
    if (a is not None and b is not None and type(a.literal) is int
            and type(b.literal) is int and a.literal != b.literal):
        return "contradiction"
    return "unresolved"


def map_copy_operand(
    *, operand_access_id: str, expected_shape: tuple[int, int],
    operations: tuple[Any, ...], accesses: Mapping[str, Any],
    global_buffer_ids: frozenset[str], expressions: Mapping[str, Any],
    pipeline_buffers: tuple[Any, ...] = (),
    source_phase_ids: Mapping[str, tuple[str, ...]] | None = None,
) -> CopyOperandMapping:
    """Map a unique direct typed copy to a contraction's physical matrix view.

    Only ordered dimension embedding is accepted. A discarded dimension must
    select one element; a target matrix dimension of size one is retained.
    Unknown symbolic stage equality can consume an existing, access-specific
    pipeline relation. Contradictory constant stages never use that exception.
    """
    operand = accesses[operand_access_id]
    candidates = []
    for operation in operations:
        if operation.kind != "copy":
            continue
        source_id = _argument_access(operation, "source")
        destination_id = _argument_access(operation, "destination")
        if source_id not in accesses or destination_id not in accesses:
            continue
        if (accesses[destination_id].buffer_id == operand.buffer_id
                and accesses[source_id].buffer_id in global_buffer_ids):
            candidates.append((operation, accesses[source_id], accesses[destination_id]))
    if len(candidates) != 1:
        return CopyOperandMapping("unresolved", "contraction operand has no unique global copy source")
    operation, source, destination = candidates[0]
    views = []
    for label, access in (("source", source), ("destination", destination), ("operand", operand)):
        view, status, reason = _local_view(access, expected_shape)
        if status != "proved":
            return CopyOperandMapping(status, f"{label}: {reason}", operation.id)
        views.append(view)
    src, dst, op = views
    evidence = (operation.id, source.id, destination.id, operand.id)

    def result(status, reason, assumptions=(), extra=()):
        return CopyOperandMapping(status, reason, operation.id, src, dst, op,
                                  (*evidence, *extra), assumptions)

    if dst.matrix_dimensions != op.matrix_dimensions or dst.outer_dimensions != op.outer_dimensions:
        return result("unresolved", "destination and operand use different local buffer views")
    for d, o in zip(dst.matrix_dimensions, op.matrix_dimensions, strict=True):
        relation = _coordinate_relation(dst.index_root_ids[d], op.index_root_ids[o], expressions)
        if relation != "equal":
            return result(relation, "copy destination and operand matrix origins differ or are unproved")
    unknown_stages = False
    for d, o in zip(dst.outer_dimensions, op.outer_dimensions, strict=True):
        relation = _coordinate_relation(dst.index_root_ids[d], op.index_root_ids[o], expressions)
        if relation == "contradiction":
            return result("contradiction", "copy destination and operand select different constant stages")
        unknown_stages |= relation == "unresolved"
    if unknown_stages:
        phase_ids = source_phase_ids or {}
        matches = [buffer for buffer in pipeline_buffers
                   if destination.buffer_id in buffer.semantic_buffer_ids
                   and {destination.id, operand.id}.issubset(buffer.evidence_ids)
                   and set(phase_ids.get(source.id, ())) & set(buffer.producer_phase_ids)
                   and set(phase_ids.get(operand.id, ())) & set(buffer.consumer_phase_ids)]
        if len(matches) != 1:
            return result("unresolved", "symbolic stage selection has no unique resolved pipeline relation")
        return result("proved", "local matrix views agree via resolved pipeline relation",
                      ("cache consumes resolved pipeline access pairing; symbolic stage equality is not reproved",),
                      (matches[0].id,))
    return result("proved", "ordered copy views and local operand region agree")
