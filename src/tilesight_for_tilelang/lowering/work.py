"""Architecture-independent interpretation of semantic operations as Work."""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import replace
from math import prod
from typing import Any

from ..models import Diagnostic
from ..vnext_schema import SemanticOperationFact
from .contracts import (
    InterpretedWork,
    JsonFields,
    LogicalWorkSpec,
    MultiplicityLedger,
    MultiplicityLedgerEntry,
    WorkEvidence,
)

WORK_SCHEMA = "tl.work/v1"
_COMPARE_OPS = {"eq", "ne", "lt", "le", "gt", "ge"}
_SELECT_OPS = {"select", "if.then.else", "tirx.if.then.else", "where"}
_SFU_TOKENS = ("exp", "log", "tanh", "sin", "cos", "sqrt", "rsqrt", "rcp")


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
    return bound if type(bound) is int and bound >= 0 else None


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
    return {item.name: item.literal for item in operation.primitive_payload.arguments}


def _operation_domain(
    operation: SemanticOperationFact, facts: Any
) -> tuple[tuple[str, ...], tuple[int | str, ...]]:
    """Return only axes owned by one phase occurrence, excluding owner loops."""

    domain = facts.domains.get(operation.domain_id)
    if domain is None:
        return (), ()
    loop_axis_ids = {
        loop.axis_id
        for loop in facts.loop_ancestors(operation.region_id)
        if loop.axis_id is not None
    }
    retained = tuple(
        (axis_id, extent)
        for axis_id, extent in zip(domain.axis_ids, domain.shape, strict=True)
        if axis_id not in loop_axis_ids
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
    for access_id in operation.access_ids:
        access = facts.accesses[access_id]
        buffer = facts.buffers[access.buffer_id]
        extent = _shape_product(access.region_shape or buffer.shape, bindings)
        element_bytes = _dtype_bytes(buffer.dtype)
        if extent is None or element_bytes is None:
            return None
        footprint = extent * element_bytes
        if access.access_kind in {"read", "read_write", "atomic"}:
            read_bytes += footprint
        if access.access_kind in {"write", "read_write", "atomic"}:
            write_bytes += footprint
        records.append((access.access_kind, buffer.scope, buffer.dtype, footprint))
    return read_bytes, write_bytes, tuple(records)


def _expression_histogram(
    operation: SemanticOperationFact, facts: Any
) -> tuple[tuple[str, str, str, int], ...] | None:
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
    seen: set[str] = set()
    counts: Counter[tuple[str, str, str]] = Counter()
    stack = list(dict.fromkeys(roots))
    while stack:
        expression_id = stack.pop()
        if expression_id in seen:
            continue
        expression = facts.expressions.get(expression_id)
        if expression is None:
            return None
        seen.add(expression_id)
        stack.extend(expression.operand_ids)
        opcode = expression.opcode.lower().replace("_", ".")
        if expression.expression_class in {"literal", "reference", "load"}:
            continue
        if expression.expression_class == "unknown":
            return None
        if expression.expression_class == "cast" or opcode == "cast":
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
        parameter_bindings: JsonFields = (),
    ) -> InterpretedWork:
        bindings = dict(parameter_bindings)
        if len(bindings) != len(parameter_bindings):
            raise ValueError("Work parameter bindings cannot contain duplicates")
        if operation.kind == "opaque":
            return self._incomplete(
                operation,
                facts,
                "opaque",
                "DAG_WORK_OPAQUE",
                f"opaque call {operation.call_identity or operation.primitive_identity}",
            )
        if operation.kind in {"copy", "memory", "atomic"}:
            return self._transfer(operation, facts, bindings)
        if operation.kind == "contraction":
            return self._contraction(operation, facts, bindings)
        if operation.kind == "reduction":
            return self._reduction(operation, facts, bindings)
        if operation.kind in {"arithmetic", "elementwise", "fill"}:
            return self._pointwise(operation, facts, bindings)
        return self._incomplete(
            operation,
            facts,
            "unsupported",
            "DAG_WORK_KIND_UNSUPPORTED",
            f"no Work interpreter for semantic kind {operation.kind}",
        )

    def interpret_all(
        self, *, facts: Any, parameter_bindings: JsonFields = ()
    ) -> tuple[InterpretedWork, ...]:
        return tuple(
            self.interpret(
                operation=operation,
                facts=facts,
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
    ) -> InterpretedWork:
        evidence = WorkEvidence(
            evidence_id=f"work.evidence.{_token(operation.id)}",
            operation_ids=(operation.id,),
            semantic_fact_ids=self._evidence_ids(operation, facts),
            formula=message,
            unit="unknown",
            proof_kind=status,
        )
        return InterpretedWork(
            operation.id,
            None,
            evidence,
            status,
            (_diagnostic(code, message),),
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
        return InterpretedWork(
            operation.id,
            LogicalWorkSpec(
                schema_version=WORK_SCHEMA,
                kind=kind,
                flops=flops,
                bytes=byte_count,
                attrs=common,
                source_operation_ids=(operation.id,),
            ),
            evidence,
            "complete",
        )

    def _transfer(
        self, operation: SemanticOperationFact, facts: Any, bindings: dict[str, Any]
    ) -> InterpretedWork:
        footprint = _access_footprint(operation, facts, bindings)
        if footprint is None:
            return self._incomplete(
                operation,
                facts,
                "symbolic",
                "DAG_WORK_TRANSFER_SYMBOLIC",
                "transfer footprint or dtype is unresolved",
            )
        read_bytes, write_bytes, accesses = footprint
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
        scopes = tuple(item[1] for item in accesses)
        return self._complete(
            operation,
            facts,
            bindings,
            kind="transfer",
            flops=0,
            byte_count=max(read_bytes, write_bytes),
            attrs={
                "tl.work.engine": engine,
                "tl.work.request_bytes": max(read_bytes, write_bytes),
                "tl.work.read_bytes": read_bytes,
                "tl.work.write_bytes": write_bytes,
                "tl.work.source_scope": scopes[0] if scopes else "unknown",
                "tl.work.target_scope": scopes[-1] if scopes else "unknown",
                "tl.work.access_footprints": accesses,
            },
            formula="max(sum(read footprints), sum(write footprints))",
            unit="bytes_per_phase_occurrence",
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
        self, operation: SemanticOperationFact, facts: Any, bindings: dict[str, Any]
    ) -> InterpretedWork:
        _axis_ids, shape = _operation_domain(operation, facts)
        elements = _shape_product(shape, bindings)
        if elements is None:
            return self._incomplete(
                operation,
                facts,
                "symbolic",
                "DAG_WORK_POINTWISE_SYMBOLIC",
                "pointwise logical domain is unresolved",
            )
        histogram = _expression_histogram(operation, facts)
        if histogram is None:
            return self._incomplete(
                operation,
                facts,
                "unsupported",
                "DAG_WORK_EXPRESSION_UNSUPPORTED",
                "pointwise expression DAG contains an unknown node",
            )
        if operation.kind == "fill" and not histogram:
            histogram = (
                (
                    "assignment",
                    "fill",
                    _primary_dtype(operation, facts) or "unknown",
                    1,
                ),
            )
        totals: Counter[str] = Counter()
        for category, _opcode, _dtype, count in histogram:
            totals[category] += count * elements
        footprint = _access_footprint(operation, facts, bindings)
        if footprint is None:
            return self._incomplete(
                operation,
                facts,
                "symbolic",
                "DAG_WORK_POINTWISE_FOOTPRINT_SYMBOLIC",
                "pointwise access footprint is unresolved",
            )
        read_bytes, write_bytes, accesses = footprint
        operation_count = sum(totals.values()) - totals.get("assignment", 0)
        return self._complete(
            operation,
            facts,
            bindings,
            kind="pointwise",
            flops=operation_count,
            byte_count=read_bytes + write_bytes,
            attrs={
                "tl.work.domain_shape": shape,
                "tl.work.logical_elements": elements,
                "tl.work.expression_signature": histogram,
                "tl.work.operation_histogram": tuple(sorted(totals.items())),
                "tl.work.has_sfu": totals.get("sfu", 0) > 0,
                "tl.work.read_bytes": read_bytes,
                "tl.work.write_bytes": write_bytes,
                "tl.work.access_footprints": accesses,
            },
            formula="typed expression histogram * logical output domain",
            unit="ops_per_phase_occurrence",
        )

    def _reduction(
        self, operation: SemanticOperationFact, facts: Any, bindings: dict[str, Any]
    ) -> InterpretedWork:
        payload = _payload_literals(operation)
        _axis_ids, shape = _operation_domain(operation, facts)
        total = _shape_product(shape, bindings)
        axis = payload.get("dimension")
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
        if type(reducer) is not str or not reducer:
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


def build_work_multiplicity(
    *, semantic: Any, interpreted: tuple[InterpretedWork, ...], base: MultiplicityLedger
) -> MultiplicityLedger:
    """Extend structural multiplicity with one owner per logical Work factor."""

    operations = {item.id: item for item in semantic.operations}
    loops_by_region = {item.region_id: item for item in semantic.loops}
    regions = {item.id: item for item in semantic.regions}

    def ancestors(region_id: str) -> tuple[str, ...]:
        result: list[str] = []
        current = regions[region_id].parent_id
        while current is not None:
            result.append(current)
            current = regions[current].parent_id
        return tuple(result)

    entries = list(base.entries)
    for item in interpreted:
        if item.status != "complete" or item.work is None:
            continue
        operation = operations[item.operation_id]
        if operation.domain_id is None:
            continue
        domain = next(
            item for item in semantic.domains if item.id == operation.domain_id
        )
        loop_axis_ids = {
            loops_by_region[region_id].axis_id
            for region_id in ancestors(operation.region_id)
            if region_id in loops_by_region
            and loops_by_region[region_id].axis_id is not None
        }
        work_factors = tuple(
            (index, axis_id, extent)
            for index, (axis_id, extent) in enumerate(
                zip(domain.axis_ids, domain.shape, strict=True)
            )
            if axis_id not in loop_axis_ids and extent != 0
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
                    },
                    extent=extent,
                    applied_multiplier_owner="work",
                    representational_mirrors=(
                        f"work.{_token(operation.id)}.domain.{index}",
                    ),
                    proof_evidence_ids=(item.evidence.evidence_id,),
                )
            )
        if not work_factors and item.work.flops + item.work.bytes > 0:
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
                    representational_mirrors=(f"work.{_token(operation.id)}.identity",),
                    proof_evidence_ids=(item.evidence.evidence_id,),
                )
            )
    return MultiplicityLedger(tuple(entries))


__all__ = [
    "WORK_SCHEMA",
    "TileLangSemanticInterpreter",
    "build_work_multiplicity",
    "project_phase_work",
]
