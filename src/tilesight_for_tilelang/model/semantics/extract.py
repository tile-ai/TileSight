"""Single-pass TileLang semantic TIR to vNext Fact IR extraction.

This module is the only Phase-1 structural producer.  Derived analyzers consume
its immutable facts; they never revisit TIR to invent a parallel interpretation.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, replace
from math import isnan, prod
from typing import Any, Literal

from tilesight_for_tilelang.identity import stable_plan_id
from tilesight_for_tilelang.model.frontend.ir import expr_value, ir_value
from tilesight_for_tilelang.model.frontend.occurrence import OccurrenceIndex, StatementCursor, typed_visitor
from tilesight_for_tilelang.contracts.core import CensusReport, Diagnostic, FactSource, IRSnapshot
from tilesight_for_tilelang.model.semantics.catalog.surfaces import resolve_call_surface, resolve_tir_call_surface
from tilesight_for_tilelang.model.semantics.catalog.shuffle_calls import shuffle_call_rule
from tilesight_for_tilelang.model.semantics.registry import (
    get_semantic_tileop_handler,
    register_semantic_tileop_handler,
)
from tilesight_for_tilelang.model.semantics.literals import float_literal_from_value
from tilesight_for_tilelang.model.queries.values import PURE_VALUE_EFFECTS
from tilesight_for_tilelang.contracts.schema import (
    VNEXT_SCHEMA_VERSION,
    AccessCanonicalizationEvidence,
    ActorIntentEvidence,
    AnalysisPlanBundle,
    BufferAccessFact,
    CandidateScheduleAction,
    ContractionDomainEvidence,
    ControlFact,
    DependencyDerivationEvidence,
    DerivedEvidenceRecord,
    LogicalDomainFact,
    LogicalMultiplicityEvidence,
    MmaLoweringPolicyEvidence,
    OccurrenceDisposition,
    PrimitiveArgument,
    PrimitiveCallOccurrence,
    PrimitiveCallPayload,
    SemanticAnnotationFact,
    SemanticAxisFact,
    SemanticBufferFact,
    SemanticLaunchFact,
    SemanticLoopFact,
    SemanticOperationFact,
    SemanticRegionFact,
    SemanticStateCarryFact,
    ValueExpressionFact,
    VariableDefinitionFact,
)

_FOR_KIND = {
    0: "serial",
    1: "parallel",
    2: "vectorized",
    3: "unrolled",
    4: "thread_binding",
}

from tilesight_for_tilelang.model.semantics.catalog.control import _CONTROL_CALLS, _PERSISTENT_BREAK_CALLS

_BINARY_FIELDS = {
    "Add": ("a", "b"),
    "Sub": ("a", "b"),
    "Mul": ("a", "b"),
    "Div": ("a", "b"),
    "FloorDiv": ("a", "b"),
    "FloorMod": ("a", "b"),
    "Mod": ("a", "b"),
    "Min": ("a", "b"),
    "Max": ("a", "b"),
    "EQ": ("a", "b"),
    "NE": ("a", "b"),
    "LT": ("a", "b"),
    "LE": ("a", "b"),
    "GT": ("a", "b"),
    "GE": ("a", "b"),
    "And": ("a", "b"),
    "Or": ("a", "b"),
}

_UNARY_FIELDS = {
    "Not": "a",
}

_REDUCE_TYPES = {
    0: "sum",
    1: "abssum",
    2: "max",
    3: "min",
    4: "absmax",
    5: "bitand",
    6: "bitor",
    7: "bitxor",
}

_EXTERNAL_CALL_OPERATORS = {
    "tir.call_extern",
    "tir.call_pure_extern",
    "tirx.call_extern",
    "tirx.call_pure_extern",
}


def _select_state_carry_endpoints(
    *,
    state_buffer_ids: tuple[str, ...],
    loops: tuple[tuple[str, str], ...],
    accesses: tuple[tuple[str, str, str, str], ...],
    region_parents: dict[str, str | None],
) -> tuple[tuple[str, str, tuple[str, ...], tuple[str, ...]], ...]:
    """Infer nearest loop-carried state endpoints from fact identities.

    Access tuples are ``(access_id, buffer_id, access_kind, region_id)`` and
    loop tuples are ``(loop_id, region_id)``. Buffer identity, never its display
    name, joins reads and writes. Accesses outside a loop cannot prove a carry
    for that loop; independent sibling loops remain independent candidates.
    """

    def is_within(region_id: str, ancestor_id: str) -> bool:
        current: str | None = region_id
        visited: set[str] = set()
        while current is not None and current not in visited:
            if current == ancestor_id:
                return True
            visited.add(current)
            current = region_parents.get(current)
        return False

    candidates: list[tuple[str, str, str, tuple[str, ...], tuple[str, ...]]] = []
    for buffer_id in state_buffer_ids:
        for loop_id, loop_region_id in loops:
            loop_accesses = tuple(
                (access_id, access_kind)
                for access_id, access_buffer_id, access_kind, access_region_id in accesses
                if access_buffer_id == buffer_id
                and is_within(access_region_id, loop_region_id)
            )
            events = tuple(
                (access_id, event)
                for access_id, access_kind in loop_accesses
                for event in (
                    ("read", "write")
                    if access_kind in {"read_write", "atomic"}
                    else (access_kind,)
                )
            )
            first_write_index = next(
                (
                    index
                    for index, (_access_id, event) in enumerate(events)
                    if event == "write"
                ),
                None,
            )
            if first_write_index is None:
                continue
            # A carry needs a live-in read before any write in the iteration.
            # A write-then-read temporary is same-iteration state, not a
            # distance-1 recurrence. A later write supplies the live-out value.
            reads = tuple(
                dict.fromkeys(
                    access_id
                    for access_id, event in events[:first_write_index]
                    if event == "read"
                )
            )
            writes = tuple(
                dict.fromkeys(
                    access_id
                    for access_id, event in events[first_write_index:]
                    if event == "write"
                )
            )
            if reads and writes:
                candidates.append((loop_id, loop_region_id, buffer_id, writes, reads))

    nearest = tuple(
        candidate
        for candidate in candidates
        if not any(
            other[0] != candidate[0]
            and other[2] == candidate[2]
            and is_within(other[1], candidate[1])
            for other in candidates
        )
    )
    return tuple(
        (loop_id, buffer_id, writes, reads)
        for loop_id, _loop_region_id, buffer_id, writes, reads in nearest
    )


def _plain_string(value: Any) -> str:
    return "".join(str(value))


def _structural_token(node: Any) -> str:
    try:
        import tvm

        value = int(tvm.ir.structural_hash(node)) & ((1 << 64) - 1)
        return f"{value:016x}"
    except Exception:  # noqa: BLE001 - foreign IR fallback boundary
        return stable_plan_id(
            "vnext.ir-node-fallback",
            {"type": type(node).__name__, "value": _plain_string(node)},
        )


def _scalar(value: Any) -> Any:
    if type(value) is float:
        return float_literal_from_value(value, "float64")
    if value is None or type(value) in {int, bool, str}:
        return value
    if type(value).__name__ not in {"IntImm", "FloatImm", "StringImm"}:
        return None
    result = ir_value(value)
    if type(result) is float:
        dtype = _plain_string(getattr(value, "dtype", "float64"))
        return float_literal_from_value(
            result,
            dtype,
            source_bits_exact=not isnan(result),
        )
    if result is None or type(result) in {int, bool, str}:
        return result
    if isinstance(result, str):
        return _plain_string(result)
    return None


def _extent(value: Any) -> int | str:
    result = expr_value(value)
    if type(result) is int:
        return result
    return _plain_string(result)


def _scope(value: Any) -> str:
    raw = _plain_string(value.scope()).lower()
    if raw in {"", "global"}:
        return "global"
    if raw in {"shared", "shared.dyn", "shared.dynamic"}:
        return "dynamic_shared" if ".dyn" in raw or ".dynamic" in raw else "shared"
    if raw in {"local.fragment", "fragment"}:
        return "fragment"
    if raw == "local.var":
        return "scalar_state"
    if raw == "local":
        return "local"
    if raw in {"register", "reg"}:
        return "register"
    if raw in {"tensor_memory", "tmem"}:
        return "tensor_memory"
    if raw in {"constant", "const"}:
        return "constant"
    if raw in {"shared.barrier", "barrier", "mbarrier"}:
        return "barrier"
    return "unknown"


@dataclass
class _RegionDraft:
    id: str
    stable_id: str
    source: FactSource
    occurrence_ids: tuple[str, ...]
    kind: str
    parent_id: str | None
    child_ids: list[str]
    loop_axis_id: str | None = None
    predicate_expr_id: str | None = None
    actor_hint: str | None = None
    operation_id: str | None = None
    control_id: str | None = None


def _positive_mma_warp_tile(
    m: int,
    n: int,
    k: int,
    m_partitions: int,
    n_partitions: int,
) -> tuple[int, int, int]:
    """Return an exact positive warp tile or leave policy evidence unresolved."""

    if m_partitions <= 0 or n_partitions <= 0:
        raise ValueError("TileLang policy produced a non-positive MMA partition")
    warp_tile = (m // m_partitions, n // n_partitions, k)
    if any(item <= 0 for item in warp_tile):
        raise ValueError("TileLang policy produced a non-positive MMA warp tile")
    return warp_tile


class _SemanticExtractor:
    producer_id = "tilelang.semantic_fact_extractor"
    producer_version = "2"

    def __init__(
        self,
        snapshot: IRSnapshot,
        census: CensusReport,
        *,
        kernel_id: str,
        extern_mode: Literal["audit", "strict"] = "audit",
        occurrence_index: OccurrenceIndex | None = None,
    ) -> None:
        if extern_mode not in {"audit", "strict"}:
            raise ValueError("extern_mode must be 'audit' or 'strict'")
        self.snapshot = snapshot
        self.census = census
        self.kernel_id = kernel_id
        self.extern_mode = extern_mode
        self.prim_func = snapshot.prim_func
        self.occurrence_index = occurrence_index or OccurrenceIndex(self.prim_func.body)
        self.occurrence_index.require_bounded_expression_uses()
        self.statement_cursor = StatementCursor()
        self.active_statement: str | None = None
        self.external_value_symbols: dict[Any, dict[str, Any]] = {}
        for parameter_index, parameter in enumerate(self.prim_func.params):
            if parameter not in self.prim_func.buffer_map:
                self.external_value_symbols[parameter] = {
                    "external_symbol_name": _plain_string(parameter.name),
                    "parameter_index": parameter_index,
                }
            else:
                parameter_buffer = self.prim_func.buffer_map[parameter]
                for dimension, extent in enumerate(parameter_buffer.shape):
                    if type(extent).__name__ == "Var":
                        self.external_value_symbols.setdefault(extent, {
                            "external_symbol_name": _plain_string(extent.name),
                            "shape_parameter_index": parameter_index,
                            "shape_dimension": dimension,
                        })
        self.occurrence_ids = tuple(
            f"occ:{item.source_path}" for item in census.occurrences
        )
        self.occurrence_paths = {
            f"occ:{item.source_path}": item.source_path for item in census.occurrences
        }
        self.owned: dict[str, list[str]] = {item: [] for item in self.occurrence_ids}
        self.states: dict[str, str] = {
            item: "undecided" for item in self.occurrence_ids
        }
        self.axes: list[SemanticAxisFact] = []
        self.reducer_scopes: list[tuple[str, str]] = []
        self.buffers: list[SemanticBufferFact] = []
        self.buffer_ids: dict[tuple[Any, ...], str] = {}
        self.buffer_storages: list[tuple[Any, str]] = []
        self.expressions: list[ValueExpressionFact] = []
        self.calls: list[PrimitiveCallOccurrence] = []
        self.call_ids_by_occurrence: dict[tuple[int, str, str], str] = {}
        self.call_id_by_result_expr: dict[str, str] = {}
        self.call_payload_by_result_expr: dict[str, PrimitiveCallPayload] = {}
        self.accesses: list[BufferAccessFact] = []
        self.domains: list[LogicalDomainFact] = []
        self.annotations: list[SemanticAnnotationFact] = []
        self.operations: list[SemanticOperationFact] = []
        self.controls: list[ControlFact] = []
        self.region_drafts: list[_RegionDraft] = []
        self.region_by_id: dict[str, _RegionDraft] = {}
        self.loops: list[SemanticLoopFact] = []
        self.carries: list[SemanticStateCarryFact] = []
        self.diagnostics: list[Diagnostic] = []
        self.region_stack: list[str] = []
        self.axis_stack: list[str] = []
        self.logical_axis_stack: list[str] = []
        self.axis_variable_bindings: dict[Any, str] = {}
        self.bindings: dict[Any, VariableDefinitionFact] = {}
        self.variable_definitions: list[VariableDefinitionFact] = []
        self.local_variables: set[Any] = set()
        self.let_bindings: dict[Any, Any] = {}
        self.counts: dict[str, int] = defaultdict(int)
        self.stable_counts: dict[str, int] = defaultdict(int)
        self.occurrence_stable_counts: dict[str, int] = defaultdict(int)
        self.occurrence_anchors: dict[str, str] = {}
        self.occurrence_records = {
            occurrence_id: record
            for occurrence_id, record in zip(
                self.occurrence_ids, census.occurrences, strict=True
            )
        }
        self.occurrence_nodes: dict[str, Any] = {}
        self.mma_policy_candidates: dict[
            str, tuple[str, tuple[int, int, int], int, tuple[str, ...]]
        ] = {}

    def _bound_expression(self, value: Any) -> Any:
        """Inline lexically visible TIR Let bindings and simplify the result."""

        if not self.let_bindings:
            return value
        from tvm import arith, tirx

        return arith.Analyzer().simplify(
            tirx.stmt_functor.substitute(value, self.let_bindings)
        )

    def _index_nodes(self) -> None:
        records = self.occurrence_index.records
        if tuple(f"occ:{item.path}" for item in records) != self.occurrence_ids:
            raise ValueError("TIR occurrence index/census mismatch")
        for record in records:
            node = record.node
            if type(node).__name__ in {"Bind", "LetStmt", "Let"}:
                self.local_variables.add(node.var)
            self.occurrence_nodes[f"occ:{record.path}"] = node

    def _occurrence(self, node: Any) -> str:
        path = self.statement_cursor.stack[-1]
        occurrence_id = self.occurrence_index.statement(path, node)
        self._occurrence_anchor(occurrence_id)
        return occurrence_id

    def _expression_source(self, node: Any, occurrence_id: str, use_path: str) -> FactSource:
        source = self._source(occurrence_id)
        object_path = (
            self.occurrence_index.expression_path(node)
            if hasattr(node, "same_as") else None
        )
        return replace(source, details={
            **dict(source.details), "statement_occurrence_id": occurrence_id,
            "expression_use": use_path, "expression_object": object_path,
        })

    def _source(self, occurrence_id: str) -> FactSource:
        return FactSource(
            kind="semantic_tir",
            extractor_id=self.producer_id,
            checkpoint="semantic_tir",
            confidence="exact",
            source_ref=self.occurrence_paths[occurrence_id],
            extractor_version=self.producer_version,
        )

    def _control_source(self, occurrence_id: str, value: Any, name: str) -> FactSource:
        """Retain original direct statement form before semantic normalization."""
        source = self._source(occurrence_id)
        statement = self.occurrence_nodes[occurrence_id]
        path = self.occurrence_paths[occurrence_id]
        parent_path = path.rpartition(".stmt[")[0]
        parent = self.occurrence_index.statements.get(parent_path)
        if (type(statement).__name__ == "Evaluate"
                and type(parent).__name__ == "SeqStmt"
                and type(value).__name__ == "Call" and statement.value.same_as(value)):
            return replace(source, details={"direct_sequence_call": {
                "schema": "evaluate-call-in-sequence/v1", "statement_path": path,
                "sequence_path": parent_path, "call_identity": name,
            }})
        return source

    def _new_id(self, namespace: str) -> str:
        index = self.counts[namespace]
        self.counts[namespace] += 1
        return f"{namespace}:{index:04d}"

    def _local_occurrence_identity(self, occurrence_id: str) -> Any:
        from tvm import tirx

        node = self.occurrence_nodes[occurrence_id]
        record = self.occurrence_records[occurrence_id]
        identity: list[Any] = [
            record.node_type,
            record.op_name,
            tuple(sorted(record.field_summary.items())),
        ]
        if isinstance(node, tirx.Evaluate):
            identity.append(_structural_token(node.value))
        elif isinstance(node, tirx.For):
            identity.extend(
                (
                    _structural_token(node.min),
                    _structural_token(node.extent),
                    int(node.kind),
                    _plain_string(getattr(node.thread_binding, "thread_tag", "")),
                )
            )
        elif isinstance(node, tirx.SeqStmt):
            identity.append("ordered-sequence")
        elif type(node).__name__ == "SBlock":
            identity.extend(
                (
                    _plain_string(getattr(node, "name_hint", "")),
                    tuple(
                        (
                            _plain_string(buffer.name),
                            _plain_string(buffer.scope()),
                            tuple(_extent(item) for item in buffer.shape),
                            _plain_string(buffer.dtype),
                        )
                        for buffer in node.alloc_buffers
                    ),
                )
            )
        elif type(node).__name__ == "SBlockRealize":
            identity.extend(
                (
                    _plain_string(getattr(node.block, "name_hint", "")),
                    tuple(_structural_token(item) for item in node.iter_values),
                    _structural_token(node.predicate),
                )
            )
        elif isinstance(node, tirx.IfThenElse):
            identity.append(_structural_token(node.condition))
        else:
            identity.append(_structural_token(node))
        return tuple(identity)

    def _occurrence_anchor(self, occurrence_id: str) -> str:
        existing = self.occurrence_anchors.get(occurrence_id)
        if existing is not None:
            return existing
        parent_anchor = (
            self.region_by_id[self.region_stack[-1]].stable_id
            if self.region_stack
            else "semantic-root"
        )
        base = stable_plan_id(
            "vnext.occurrence",
            {
                "parent": parent_anchor,
                "local": self._local_occurrence_identity(occurrence_id),
            },
        )
        equivalent_index = self.occurrence_stable_counts[base]
        self.occurrence_stable_counts[base] += 1
        anchor = base if equivalent_index == 0 else f"{base}#{equivalent_index}"
        self.occurrence_anchors[occurrence_id] = anchor
        return anchor

    def _stable_id(self, namespace: str, occurrence_id: str, payload: Any) -> str:
        stable_refs = {
            item.id: item.stable_id
            for collection in (
                self.axes,
                self.buffers,
                self.expressions,
                self.variable_definitions,
                self.calls,
                self.accesses,
                self.domains,
                self.annotations,
                self.operations,
                self.controls,
                self.loops,
                self.carries,
            )
            for item in collection
        }
        stable_refs.update({item.id: item.stable_id for item in self.region_drafts})

        def canonical(value: Any) -> Any:
            if type(value) is str:
                return stable_refs.get(value, value)
            if type(value) in {tuple, list}:
                return tuple(canonical(item) for item in value)
            if type(value) is dict:
                return {
                    str(key): canonical(child)
                    for key, child in sorted(
                        value.items(), key=lambda item: str(item[0])
                    )
                }
            return value

        occurrence_anchor = self._occurrence_anchor(occurrence_id)
        base = stable_plan_id(
            f"vnext.{namespace}",
            {"occurrence": occurrence_anchor, "payload": canonical(payload)},
        )
        duplicate_index = self.stable_counts[base]
        self.stable_counts[base] += 1
        return base if duplicate_index == 0 else f"{base}#{duplicate_index}"

    def _own(self, occurrence_id: str, fact_id: str, state: str) -> None:
        if fact_id not in self.owned[occurrence_id]:
            self.owned[occurrence_id].append(fact_id)
        rank = {
            "undecided": -1,
            "explicitly_non_executable": 0,
            "decoded_region_metadata": 1,
            "decoded_control": 2,
            "decoded_operation": 3,
            "opaque_executable": 4,
        }
        if rank[state] > rank[self.states[occurrence_id]]:
            self.states[occurrence_id] = state

    def _finalize_undecided_occurrences(self) -> None:
        """Fail closed for statement kinds not handled by the structural visitor."""

        from tvm import tirx

        for occurrence_id in self.occurrence_ids:
            if self.states[occurrence_id] != "undecided":
                continue
            node = self.occurrence_nodes[occurrence_id]
            node_type = type(node).__name__
            if isinstance(node, tirx.Stmt) and node_type != "SBlock":
                operation_id = self._new_id("operation")
                operation = SemanticOperationFact(
                    operation_id,
                    self._stable_id(
                        "operation", occurrence_id, ("unknown_statement", node_type)
                    ),
                    self._source(occurrence_id),
                    (occurrence_id,),
                    "opaque",
                    "pending",
                    self._active_domain(occurrence_id),
                    call_identity=f"tirx.statement.{node_type}",
                    side_effect_status="unknown",
                    primitive_payload=PrimitiveCallPayload(
                        schema_id=f"tirx.statement/{node_type}/v1",
                        call_identity=f"tirx.statement.{node_type}",
                    ),
                )
                self.operations.append(operation)
                self._operation_region(occurrence_id, operation, opaque=True)
                self.diagnostics.append(
                    Diagnostic(
                        code="VNEXT_UNKNOWN_EXECUTABLE_STATEMENT",
                        severity="warning",
                        message=(
                            f"Statement {node_type} has no structural semantic handler"
                        ),
                        source_path=self.occurrence_paths[occurrence_id],
                        category="unsupported",
                        stage="semantic_extract",
                        boundary="adapter.semantic.statement_handler",
                    )
                )
            else:
                self.states[occurrence_id] = "explicitly_non_executable"

    def _new_region(
        self,
        occurrence_id: str,
        kind: str,
        *,
        parent_id: str | None = None,
        loop_axis_id: str | None = None,
        predicate_expr_id: str | None = None,
        actor_hint: str | None = None,
        operation_id: str | None = None,
        control_id: str | None = None,
        state: str = "decoded_region_metadata",
    ) -> str:
        region_id = self._new_id("region")
        parent = (
            parent_id
            if parent_id is not None
            else (self.region_stack[-1] if self.region_stack else None)
        )
        draft = _RegionDraft(
            region_id,
            self._stable_id(
                "region",
                occurrence_id,
                (
                    kind,
                    None if parent is None else self.region_by_id[parent].stable_id,
                    loop_axis_id,
                    predicate_expr_id,
                    operation_id,
                    control_id,
                ),
            ),
            self._source(occurrence_id),
            (occurrence_id,),
            kind,
            parent,
            [],
            loop_axis_id,
            predicate_expr_id,
            actor_hint,
            operation_id,
            control_id,
        )
        self.region_drafts.append(draft)
        self.region_by_id[region_id] = draft
        if parent is not None:
            self.region_by_id[parent].child_ids.append(region_id)
        self._own(occurrence_id, region_id, state)
        return region_id

    def _add_buffer(self, buffer: Any, occurrence_id: str, role: str,
                    *, allocation_origin: str = "unproven") -> str:
        storage_id = next((identity for data, identity in self.buffer_storages
                           if data.same_as(buffer.data)), None)
        if storage_id is None:
            storage_id = f"storage:{len(self.buffer_storages):04d}"
            self.buffer_storages.append((buffer.data, storage_id))
        identity_key = (
            storage_id,
            tuple(_structural_token(item) for item in buffer.shape),
            tuple(_structural_token(item) for item in (buffer.strides or ())),
            _structural_token(buffer.elem_offset),
            _plain_string(buffer.scope()),
            _plain_string(buffer.dtype),
        )
        display = (
            _plain_string(buffer.name),
            _plain_string(buffer.scope()),
            tuple(_extent(item) for item in buffer.shape),
            _plain_string(buffer.dtype),
        )
        if identity_key in self.buffer_ids:
            buffer_id = self.buffer_ids[identity_key]
            if allocation_origin != "unproven":
                position = next(i for i, b in enumerate(self.buffers) if b.id == buffer_id)
                fact = self.buffers[position]
                self.buffers[position] = replace(fact, source=replace(fact.source, details={
                    **dict(fact.source.details), "allocation_origin": allocation_origin,
                }))
            return buffer_id
        buffer_id = self._new_id("buffer")
        fact = SemanticBufferFact(
            buffer_id,
            self._stable_id(
                "buffer",
                occurrence_id,
                (
                    display[0],
                    display[2],
                    display[3],
                    display[1],
                ),
            ),
            replace(self._source(occurrence_id), details={
                "storage_identity_schema": "1", "storage_identity": storage_id,
                "allocation_origin": allocation_origin,
            }),
            (occurrence_id,),
            display[0],
            display[2],
            display[3],
            _scope(buffer),
            role if role in {"input", "output", "workspace"} else "unknown",
        )
        self.buffers.append(fact)
        self.buffer_ids[identity_key] = buffer_id
        shape_refs = tuple(None if type(x) is int else self._expression(
            node, occurrence_id, disposition_state="decoded_region_metadata",
            use_path=f"buffer[{buffer_id}].shape[{position}]",
        ) for position, (x, node) in enumerate(zip(display[2], buffer.shape)))
        if any(shape_refs):
            pos = next(i for i, b in enumerate(self.buffers) if b.id == buffer_id)
            self.buffers[pos] = replace(fact, source=replace(fact.source, details={
                **dict(fact.source.details), "shape_expr_ids": shape_refs,
            }))
        self._own(occurrence_id, buffer_id, "decoded_region_metadata")
        return buffer_id

    def _expression(
        self,
        node: Any,
        occurrence_id: str,
        *,
        root_kind: str = "value",
        access_kind: str = "read",
        disposition_state: str = "decoded_operation",
        use_path: str = "value",
    ) -> str:
        from tvm import tirx

        node_type = type(node).__name__
        if isinstance(node, tirx.BufferLoad) and root_kind != "value":
            load_id = self._expression(
                node,
                occurrence_id,
                root_kind="value",
                access_kind=access_kind,
                disposition_state=disposition_state,
                use_path=use_path,
            )
            expression_id = self._new_id("expr")
            fact = ValueExpressionFact(
                expression_id,
                self._stable_id(
                    "expr", occurrence_id, ("address.from_value", load_id, root_kind)
                ),
                self._expression_source(node, occurrence_id, use_path),
                (occurrence_id,),
                root_kind,
                "address.from_value",
                _plain_string(getattr(node, "dtype", "unknown")),
                "reference",
                (load_id,),
            )
            self.expressions.append(fact)
            self._own(occurrence_id, expression_id, disposition_state)
            return expression_id
        operands: list[str] = []
        literal = _scalar(node)
        expression_class = "literal" if literal is not None else "unknown"
        opcode = node_type.lower()
        access_leaf_id = None
        opaque_call_identity: str | None = None
        opaque_call_occurrence: str | None = None
        opaque_call_surface = None
        definition_id = None
        effectful_call_surface = None
        call_argument_expr_ids: tuple[str | None, ...] | None = None
        if isinstance(node, tirx.BufferLoad):
            index_ids = tuple(
                self._expression(
                    index,
                    occurrence_id,
                    root_kind="address",
                    disposition_state=disposition_state,
                    use_path=f"{use_path}.indices[{position}]",
                )
                for position, index in enumerate(node.indices)
            )
            buffer_id = self._add_buffer(node.buffer, occurrence_id, "workspace")
            access_leaf_id = self._new_id("access")
            access = BufferAccessFact(
                access_leaf_id,
                self._stable_id(
                    "access", occurrence_id, (buffer_id, access_kind, index_ids)
                ),
                self._expression_source(node, occurrence_id, use_path),
                (occurrence_id,),
                buffer_id,
                access_kind,
                index_ids,
                region_shape=(1,) * len(index_ids),
                enclosing_axis_ids=tuple(self.logical_axis_stack),
            )
            self.accesses.append(access)
            self._own(occurrence_id, access.id, disposition_state)
            expression_class = "load"
            opcode = "buffer.load"
            literal = None
        elif node_type == "Var":
            expression_class = "reference"
            variable_name = _plain_string(getattr(node, "name", node))
            opcode = f"var:{variable_name}"
            if node in self.bindings:
                definition = self.bindings[node]
                operands.append(definition.value_expr_id)
                definition_id = definition.id
            elif node in self.local_variables:
                # A lexical definition outside the active scope is not a new
                # runtime parameter. Preserve it as unresolved semantic input.
                expression_class = "unknown"
            literal = None
        elif node_type == "Cast":
            expression_class = "cast"
            operands.append(
                self._expression(
                    node.value,
                    occurrence_id,
                    disposition_state=disposition_state,
                    use_path=f"{use_path}.value",
                )
            )
            literal = None
        elif node_type in _BINARY_FIELDS:
            expression_class = "compute"
            operands.extend(
                self._expression(
                    getattr(node, field),
                    occurrence_id,
                    disposition_state=disposition_state,
                    use_path=f"{use_path}.{field}",
                )
                for field in _BINARY_FIELDS[node_type]
            )
            literal = None
        elif node_type in _UNARY_FIELDS:
            expression_class = "compute"
            operands.append(
                self._expression(
                    getattr(node, _UNARY_FIELDS[node_type]),
                    occurrence_id,
                    disposition_state=disposition_state,
                    use_path=f"{use_path}.{_UNARY_FIELDS[node_type]}",
                )
            )
            literal = None
        elif isinstance(node, tirx.Call):
            call_operator = _plain_string(getattr(node.op, "name", node.op))
            opcode = call_operator
            external_callee = None
            if call_operator in _EXTERNAL_CALL_OPERATORS and node.args:
                callee_symbol = _scalar(node.args[0])
                if isinstance(callee_symbol, str):
                    external_callee = callee_symbol
            call_surface = resolve_tir_call_surface(node)
            computational_effects = PURE_VALUE_EFFECTS
            expression_class = "compute" if call_surface is not None else "unknown"
            if call_surface is not None and call_surface.semantic_opcode is not None:
                opcode = call_surface.semantic_opcode
            if call_surface is not None and not (
                set(call_surface.effect_set) <= computational_effects
            ):
                effectful_call_surface = call_surface
                opaque_call_occurrence = occurrence_id
            elif expression_class == "unknown":
                opaque_call_identity = call_operator
                opaque_call_surface = call_surface
                opaque_call_occurrence = occurrence_id
            argument_expr_ids: list[str | None] = []
            for position, item in enumerate(node.args):
                if type(item).__name__ in {"Buffer", "BufferRegion"}:
                    argument_expr_ids.append(None)
                    continue
                expression_id = self._expression(
                    item,
                    occurrence_id,
                    disposition_state=disposition_state,
                    use_path=f"{use_path}.args[{position}]",
                )
                argument_expr_ids.append(expression_id)
                operands.append(expression_id)
            call_argument_expr_ids = tuple(argument_expr_ids)
            literal = None
        elif node_type == "Select":
            expression_class = "compute"
            operands.extend(
                self._expression(
                    getattr(node, field),
                    occurrence_id,
                    disposition_state=disposition_state,
                    use_path=f"{use_path}.{field}",
                )
                for field in ("condition", "true_value", "false_value")
            )
            literal = None
        elif node_type == "Let":
            expression_class = "unknown"
            literal = None
        elif literal is None:
            generic_fields = tuple(
                field
                for field in ("value", "base", "stride", "lanes")
                if hasattr(node, field)
            )
            if generic_fields:
                expression_class = "compute"
                operands.extend(
                    self._expression(
                        getattr(node, field),
                        occurrence_id,
                        disposition_state=disposition_state,
                        use_path=f"{use_path}.{field}",
                    )
                    for field in generic_fields
                )
        expression_id = self._new_id("expr")
        expression_source = self._expression_source(node, occurrence_id, use_path)
        if node_type == "Var" and node in self.axis_variable_bindings:
            expression_source = replace(
                expression_source,
                details={**dict(expression_source.details),
                         "bound_axis_fact_id": self.axis_variable_bindings[node]},
            )
        elif node_type == "Var" and definition_id is None and node in self.external_value_symbols:
            expression_source = replace(
                expression_source,
                details={**dict(expression_source.details), **self.external_value_symbols[node]},
            )
        fact = ValueExpressionFact(
            expression_id,
            self._stable_id(
                "expr", occurrence_id, (opcode, tuple(operands), root_kind, literal)
            ),
            expression_source,
            (occurrence_id,),
            root_kind,
            opcode,
            _plain_string(getattr(node, "dtype", "unknown")),
            expression_class,
            tuple(operands),
            literal,
            access_leaf_id,
            definition_id,
        )
        self.expressions.append(fact)
        self._own(occurrence_id, expression_id, disposition_state)
        call_payload = None
        call_fact_id = None
        if isinstance(node, tirx.Call):
            call_occurrence = occurrence_id
            call_payload = self._call_payload(
                node,
                call_occurrence,
                expression_ids=call_argument_expr_ids,
                result_expr_ids=(expression_id,),
                use_path=use_path,
            )
            call_fact_id = self._record_call(node, call_occurrence, call_payload, use_path=use_path)
            self.call_id_by_result_expr[expression_id] = call_fact_id
            self.call_payload_by_result_expr[expression_id] = call_payload
            shuffle = shuffle_call_rule(call_payload.call_identity)
            if shuffle is not None and resolve_tir_call_surface(node) is not None:
                member = shuffle.member(
                    call_fact_id, expression_id, operands,
                    int(node.args[0].value), int(node.args[3].value),
                    tuple(axis.id for axis in self.axes if axis.id in self.axis_stack
                          and (axis.binding_tag or "").startswith("threadIdx")),
                )
                expression_index = next(
                    index for index, item in enumerate(self.expressions)
                    if item.id == expression_id
                )
                self.expressions[expression_index] = replace(
                    fact, source=replace(fact.source, details={
                        **dict(fact.source.details), "warp_shuffle": member,
                    }),
                )
        if effectful_call_surface is not None:
            call_occurrence = opaque_call_occurrence or occurrence_id
            # Argument loads remain owned by the enclosing value expression.
            # The effectful call itself is represented by its exact call
            # occurrence/effect set, avoiding duplicate ownership of the same
            # BufferAccessFact by both producer and consumer actions.
            access_ids: tuple[str, ...] = ()
            operation_id = self._new_id("operation")
            operation = SemanticOperationFact(
                operation_id,
                self._stable_id(
                    "operation",
                    call_occurrence,
                    (
                        "effectful_expression_call",
                        effectful_call_surface.operator,
                        tuple(operands),
                    ),
                ),
                self._expression_source(node, call_occurrence, use_path),
                (call_occurrence,),
                effectful_call_surface.semantic_kind
                or (
                    "atomic"
                    if "atomic" in effectful_call_surface.effect_set
                    else "memory"
                ),
                "pending",
                self._active_domain(call_occurrence),
                (expression_id,),
                access_ids,
                primitive_identity=effectful_call_surface.operator,
                call_identity=effectful_call_surface.operator,
                side_effect_status=effectful_call_surface.legacy_side_effect_status,
                primitive_payload=call_payload,
                call_occurrence_id=call_fact_id,
            )
            self.operations.append(operation)
            self._operation_region(call_occurrence, operation)
        if opaque_call_identity is not None:
            call_occurrence = opaque_call_occurrence or occurrence_id
            operation_id = self._new_id("operation")
            operation = SemanticOperationFact(
                operation_id,
                self._stable_id(
                    "operation",
                    call_occurrence,
                    ("unknown_expression_call", opaque_call_identity, tuple(operands)),
                ),
                self._expression_source(node, call_occurrence, use_path),
                (call_occurrence,),
                "opaque",
                "pending",
                self._active_domain(call_occurrence),
                (expression_id,),
                call_identity=opaque_call_identity,
                side_effect_status=(
                    "unknown"
                    if opaque_call_surface is None
                    else opaque_call_surface.legacy_side_effect_status
                ),
                primitive_payload=call_payload,
                call_occurrence_id=call_fact_id,
            )
            self.operations.append(operation)
            self._operation_region(call_occurrence, operation, opaque=True)
            diagnostic_code = (
                "VNEXT_EXPRESSION_CALL_POSITION_UNSUPPORTED"
                if opaque_call_surface is not None
                else "VNEXT_EXTERNAL_CALL_UNREGISTERED"
                if opaque_call_identity in _EXTERNAL_CALL_OPERATORS
                else "VNEXT_UNKNOWN_EXPRESSION_CALL_EFFECT"
            )
            self.diagnostics.append(
                Diagnostic(
                    code=diagnostic_code,
                    severity="warning",
                    message=(
                        f"Registered call {opaque_call_identity} cannot be modeled "
                        "in expression position"
                        if opaque_call_surface is not None
                        else f"Expression call {opaque_call_identity} has no "
                        "registered semantic effect"
                    ),
                    source_path=self.occurrence_paths[call_occurrence],
                    category="unsupported",
                    stage="semantic_extract",
                    boundary=(
                        "adapter.semantic.expression_position"
                        if opaque_call_surface is not None
                        else "adapter.semantic.external_call"
                        if opaque_call_identity in _EXTERNAL_CALL_OPERATORS
                        else "adapter.semantic.expression_call"
                    ),
                )
            )
        return expression_id

    def _add_domain(
        self,
        occurrence_id: str,
        axis_ids: tuple[str, ...],
        shape: tuple[int | str, ...],
    ) -> str | None:
        if not shape:
            return None
        domain_id = self._new_id("domain")
        mapping = "identity" if all(type(item) is int for item in shape) else "symbolic"
        domain = LogicalDomainFact(
            domain_id,
            self._stable_id("domain", occurrence_id, (axis_ids, shape)),
            self._source(occurrence_id),
            (occurrence_id,),
            axis_ids,
            shape,
            mapping,
        )
        self.domains.append(domain)
        self._own(occurrence_id, domain_id, "decoded_operation")
        return domain_id

    def _active_domain(self, occurrence_id: str) -> str | None:
        axes = [item for item in self.axes if item.id in self.logical_axis_stack]
        return self._add_domain(
            occurrence_id,
            tuple(item.id for item in axes),
            tuple(item.extent for item in axes),
        )

    def _operation_region(
        self,
        occurrence_id: str,
        operation: SemanticOperationFact,
        *,
        opaque: bool = False,
    ) -> str:
        region_id = self._new_region(
            occurrence_id,
            "operation" if not opaque else "unknown",
            operation_id=operation.id,
            state="opaque_executable" if opaque else "decoded_operation",
        )
        self.operations[-1] = replace(operation, region_id=region_id)
        self._own(
            occurrence_id,
            operation.id,
            "opaque_executable" if opaque else "decoded_operation",
        )
        return region_id

    def _visit_buffer_store(self, store: Any) -> None:
        occurrence_id = self._occurrence(store)
        value_id = self._expression(store.value, occurrence_id)
        index_ids = tuple(
            self._expression(index, occurrence_id, root_kind="address", use_path=f"indices[{position}]")
            for position, index in enumerate(store.indices)
        )
        buffer_id = self._add_buffer(store.buffer, occurrence_id, "workspace")
        access_id = self._new_id("access")
        access = BufferAccessFact(
            access_id,
            self._stable_id(
                "access", occurrence_id, (buffer_id, "write", index_ids, value_id)
            ),
            self._source(occurrence_id),
            (occurrence_id,),
            buffer_id,
            "write",
            index_ids,
            value_root_id=value_id,
            region_shape=(1,) * len(index_ids),
            enclosing_axis_ids=tuple(self.logical_axis_stack),
        )
        self.accesses.append(access)
        self._own(occurrence_id, access_id, "decoded_operation")
        related_accesses = tuple(
            item.id for item in self.accesses if occurrence_id in item.occurrence_ids
        )
        domain_id = self._active_domain(occurrence_id)
        operation_id = self._new_id("operation")
        operation = SemanticOperationFact(
            operation_id,
            self._stable_id(
                "operation", occurrence_id, ("buffer_store", related_accesses)
            ),
            self._source(occurrence_id),
            (occurrence_id,),
            "elementwise",
            "pending",
            domain_id,
            (value_id,),
            related_accesses,
            side_effect_status="read_write" if len(related_accesses) > 1 else "write",
        )
        self.operations.append(operation)
        self._operation_region(occurrence_id, operation)

    def _visit_bind(self, bind: Any) -> None:
        occurrence_id = self._occurrence(bind)
        value_id = self._expression(bind.value, occurrence_id)
        expression_ids = {
            item.id for item in self.expressions if occurrence_id in item.occurrence_ids
        }
        rng_calls = tuple(
            item.opcode
            for item in self.expressions
            if item.id in expression_ids
            and item.opcode.startswith(("tl.rng", "tl.rand"))
        )
        access_ids = tuple(
            item.id for item in self.accesses if occurrence_id in item.occurrence_ids
        )
        operation_id = self._new_id("operation")
        call_identity = rng_calls[0] if rng_calls else None
        operation = SemanticOperationFact(
            operation_id,
            self._stable_id(
                "operation",
                occurrence_id,
                ("bind", _plain_string(bind.var.name), value_id, call_identity),
            ),
            self._source(occurrence_id),
            (occurrence_id,),
            "primitive" if call_identity is not None else "arithmetic",
            "pending",
            self._active_domain(occurrence_id),
            (value_id,),
            access_ids,
            primitive_identity=call_identity,
            call_identity=call_identity,
            side_effect_status=(
                "read_write"
                if call_identity is not None
                else "read"
                if access_ids
                else "pure"
            ),
            primitive_payload=(
                self.call_payload_by_result_expr.get(value_id)
                if call_identity is not None
                else None
            ),
            call_occurrence_id=(
                self.call_id_by_result_expr.get(value_id)
                if type(bind.value).__name__ == "Call"
                else None
            ),
        )
        self.operations.append(operation)
        self._operation_region(occurrence_id, operation)
        operation = self.operations[-1]
        definition_id = self._new_id("definition")
        definition = VariableDefinitionFact(
            definition_id,
            self._stable_id("definition", occurrence_id, (operation.id, value_id)),
            self._source(occurrence_id),
            (occurrence_id,),
            _plain_string(bind.var.name),
            "let_stmt" if type(bind).__name__ == "LetStmt" else "bind",
            value_id,
            operation.id,
            operation.region_id,
            operation.domain_id,
        )
        self.variable_definitions.append(definition)
        self.bindings[bind.var] = definition
        self._own(occurrence_id, definition.id, "decoded_operation")

    def _call_name(self, call: Any) -> str:
        return _plain_string(getattr(call.op, "name", call.op))

    def _call_payload(
        self,
        call: Any,
        occurrence_id: str,
        *,
        expression_ids: tuple[str | None, ...] | None = None,
        result_expr_ids: tuple[str, ...] = (),
        use_path: str = "value",
    ) -> PrimitiveCallPayload:
        name = self._call_name(call)
        is_external = name in _EXTERNAL_CALL_OPERATORS
        arguments: list[PrimitiveArgument] = []
        for index, item in enumerate(call.args):
            literal = _scalar(item)
            expr_ids: tuple[str, ...] = ()
            semantic_fact_ids: tuple[str, ...] = ()
            item_type = type(item).__name__
            role = "unknown"
            if item_type == "Buffer":
                semantic_fact_ids = (
                    self._add_buffer(item, occurrence_id, "workspace"),
                )
                role = "buffer"
            elif item_type == "BufferRegion":
                access_id, _shape = self._region_access(
                    occurrence_id,
                    item.buffer,
                    item.region,
                    "unknown",
                    use_path=f"{use_path}.args[{index}].region",
                )
                semantic_fact_ids = (access_id,)
                role = "buffer_region"
            elif item_type == "Call" and self._call_name(item) == "tl.tileop.region":
                from tilesight_for_tilelang.model.frontend.compat import build_tileop

                region = build_tileop(item)
                access_kind = {1: "read", 2: "write", 3: "read_write"}.get(
                    int(ir_value(region.access_mask)), "unknown"
                )
                access_id, _shape = self._region_access(
                    occurrence_id,
                    region.buffer,
                    region.ranges,
                    access_kind,
                    use_path=f"{use_path}.args[{index}].region",
                )
                semantic_fact_ids = (access_id,)
                role = "buffer_region"
            elif literal is None:
                existing = None if expression_ids is None else expression_ids[index]
                expr_ids = (
                    existing
                    if existing is not None
                    else self._expression(item, occurrence_id, use_path=f"{use_path}.args[{index}]"),
                )
                role = "scalar"
            elif index == 0 and is_external:
                role = "callee_symbol"
            else:
                role = "literal"
                if is_external:
                    existing = None if expression_ids is None else expression_ids[index]
                    expr_ids = (
                        existing
                        if existing is not None
                        else self._expression(item, occurrence_id, use_path=f"{use_path}.args[{index}]"),
                    )
            arguments.append(
                PrimitiveArgument(
                    name="callee_symbol" if role == "callee_symbol" else f"arg{index}",
                    role=role,
                    value_expr_ids=expr_ids,
                    semantic_fact_ids=semantic_fact_ids,
                    literal=literal,
                )
            )
        callee = arguments[0].literal if is_external and arguments else None
        schema_suffix = f"/{callee}" if type(callee) is str and callee else ""
        return PrimitiveCallPayload(
            schema_id=f"tilelang.call/{name}{schema_suffix}/v1",
            call_identity=name,
            arguments=tuple(arguments),
            result_expr_ids=result_expr_ids,
        )

    def _record_call(
        self,
        call: Any,
        occurrence_id: str,
        payload: PrimitiveCallPayload,
        *,
        use_path: str = "value",
    ) -> str:
        node_key = (self.occurrence_index.objects.intern(call), occurrence_id, use_path)
        existing_id = self.call_ids_by_occurrence.get(node_key)
        if existing_id is not None:
            existing_index = next(
                index for index, item in enumerate(self.calls) if item.id == existing_id
            )
            existing = self.calls[existing_index]
            if payload.result_expr_ids and not existing.result_expr_ids:
                self.calls[existing_index] = replace(
                    existing, result_expr_ids=payload.result_expr_ids
                )
            return existing_id
        operator = self._call_name(call)
        external_callee = None
        if operator in _EXTERNAL_CALL_OPERATORS and call.args:
            candidate = _scalar(call.args[0])
            external_callee = candidate if type(candidate) is str else None
        surface = resolve_tir_call_surface(call)
        call_id = self._new_id("call")
        callee_identity = external_callee or operator
        argument_expr_ids = tuple(
            expression_id
            for argument in payload.arguments
            for expression_id in argument.value_expr_ids
        )
        argument_fact_ids = tuple(
            fact_id
            for argument in payload.arguments
            for fact_id in argument.semantic_fact_ids
        )
        fact = PrimitiveCallOccurrence(
            call_id,
            self._stable_id(
                "call",
                occurrence_id,
                (
                    operator,
                    external_callee,
                    argument_expr_ids,
                    argument_fact_ids,
                    payload.result_expr_ids,
                ),
            ),
            self._expression_source(call, occurrence_id, use_path),
            (occurrence_id,),
            None if surface is None else surface.surface_id,
            operator,
            callee_identity,
            argument_expr_ids,
            argument_fact_ids,
            payload.result_expr_ids,
            ("opaque",) if surface is None else surface.effect_set,
            "opaque" if surface is None else "exact",
        )
        self.calls.append(fact)
        self.call_ids_by_occurrence[node_key] = call_id
        self._own(
            occurrence_id,
            call_id,
            "opaque_executable" if surface is None else "decoded_operation",
        )
        return call_id

    def _primitive_axis(
        self,
        occurrence_id: str,
        name: str,
        extent: int | str,
        kind: str,
        *,
        extent_access_id: str | None = None,
        extent_dimension: int | None = None,
    ) -> str:
        axis_id = self._new_id("axis")
        details = {"quantity_region_id": self.region_stack[-1]}
        if extent_access_id is not None and extent_dimension is not None:
            access = next(a for a in self.accesses if a.id == extent_access_id)
            refs = access.source.details.get('region_shape_expr_ids', ())
            if extent_dimension < len(refs):
                details['extent_expr_id'] = refs[extent_dimension]
                details['extent_access_id'] = extent_access_id
                details['extent_dimension'] = extent_dimension
        axis = SemanticAxisFact(
            axis_id,
            self._stable_id("axis", occurrence_id, (name, extent, kind)),
            replace(self._source(occurrence_id), details=details),
            (occurrence_id,),
            name,
            extent,
            kind,
        )
        self.axes.append(axis)
        self._own(occurrence_id, axis_id, "decoded_operation")
        return axis_id

    def _region_access(
        self,
        occurrence_id: str,
        buffer: Any,
        ranges: Any,
        access_kind: str,
        *,
        requested_transport: str | None = None,
        use_path: str = "region",
    ) -> tuple[str, tuple[int | str, ...]]:
        buffer_id = self._add_buffer(buffer, occurrence_id, "workspace")
        range_items = tuple(ranges)
        index_ids = tuple(
            self._expression(item.min, occurrence_id, root_kind="address",
                             use_path=f"{use_path}[{position}].min")
            for position, item in enumerate(range_items)
        )
        shape = tuple(
            _extent(self._bound_expression(item.extent)) for item in range_items
        )
        access_id = self._new_id("access")
        access = BufferAccessFact(
            access_id,
            self._stable_id(
                "access",
                occurrence_id,
                (buffer_id, access_kind, index_ids, shape, requested_transport),
            ),
            replace(self._source(occurrence_id), details={
                "expression_use": use_path,
                "statement_occurrence_id": occurrence_id,
                "region_shape_expr_ids": tuple(None if type(x) is int else self._expression(
                    self._bound_expression(item.extent), occurrence_id,
                    disposition_state="decoded_region_metadata",
                    use_path=f"{use_path}[{position}].extent",
                ) for position, (x, item) in enumerate(zip(shape, range_items))),
            }),
            (occurrence_id,),
            buffer_id,
            access_kind,
            index_ids,
            requested_transport=requested_transport,
            region_shape=shape,
            enclosing_axis_ids=tuple(self.logical_axis_stack),
        )
        self.accesses.append(access)
        self._own(occurrence_id, access_id, "decoded_operation")
        return access_id, shape

    def _known_tileop(
        self,
        call: Any,
        occurrence_id: str,
    ) -> (
        tuple[
            str,
            tuple[str, ...],
            str | None,
            PrimitiveCallPayload,
            str,
        ]
        | None
    ):
        name = self._call_name(call)
        handler = get_semantic_tileop_handler(name)
        if handler is None:
            return None
        from tilesight_for_tilelang.model.frontend.compat import build_tileop

        built = build_tileop(call)
        decoded = handler(self, built, occurrence_id, name)
        surface = resolve_call_surface(name)
        if surface is not None and surface.synchronization_protocol == "tma_submit":
            from tilesight_for_tilelang.model.semantics.catalog.tma import tma_arrival_arguments
            annotations = getattr(call, "annotations", None)
            kind, access_ids, domain_id, payload, effect = decoded
            decoded = (kind, access_ids, domain_id, replace(
                payload, arguments=(*payload.arguments, *tma_arrival_arguments(annotations, ir_value))), effect)
            barrier = annotations.get("barrier") if annotations is not None else None
            if barrier is not None:
                from tvm import tirx

                if not isinstance(barrier, tirx.BufferLoad) or len(barrier.indices) != 1:
                    raise ValueError("TMA completion barrier must be a one-slot BufferLoad")
                buffer_id = self._add_buffer(barrier.buffer, occurrence_id, "workspace")
                slot_id = self._expression(
                    barrier.indices[0], occurrence_id,
                    disposition_state="decoded_region_metadata",
                    use_path="value.annotations.barrier.indices[0]",
                )
                kind, accesses, domain, payload, effect = decoded
                decoded = (kind, accesses, domain, replace(
                    payload, arguments=(*payload.arguments, PrimitiveArgument(
                        "completion_barrier", "synchronization",
                        semantic_fact_ids=(buffer_id,), value_expr_ids=(slot_id,),
                    )),
                ), effect)
        return decoded

    def _decode_builtin_tileop(
        self,
        built: Any,
        occurrence_id: str,
        name: str,
    ) -> tuple[str, tuple[str, ...], str | None, PrimitiveCallPayload, str]:
        access_ids: list[str] = []
        arguments: list[PrimitiveArgument] = []
        domain_id: str | None = None
        kind = "primitive"
        side_effect = "read_write"
        if name in {"tl.tileop.copy", "tl.tileop.tma_copy", "tl.tileop.async_copy"}:
            transport = "tma" if name == "tl.tileop.tma_copy" else None
            if name == "tl.tileop.copy":
                from tilesight_for_tilelang.model.semantics.catalog.async_copy import managed_copy_arguments
                policy = managed_copy_arguments(built.annotations, ir_value)
                arguments.extend(policy)
                if policy and policy[0].literal == 1:
                    if str(built.src.scope()) != "global" or not str(built.dst.scope()).startswith("shared"):
                        raise ValueError("managed async copy requires global-to-shared regions")
                    transport = "cp_async"
            if name == "tl.tileop.async_copy":
                annotation = built.annotations.get("no_implicit_async_commit_wait")
                if annotation is not None and ir_value(annotation) != 0:
                    raise ValueError("explicit async_copy has no implicit commit contract")
                if str(built.src.scope()) != "global" or not str(built.dst.scope()).startswith("shared"):
                    raise ValueError("explicit async_copy requires global-to-shared regions")
                transport = "cp_async"
            source_id, _source_shape = self._region_access(
                occurrence_id,
                built.src,
                built.src_range,
                "read",
                requested_transport=transport,
                use_path="tileop.source.region",
            )
            target_id, target_shape = self._region_access(
                occurrence_id,
                built.dst,
                built.dst_range,
                "write",
                requested_transport=transport,
                use_path="tileop.destination.region",
            )
            access_ids.extend((source_id, target_id))
            axes = tuple(
                self._primitive_axis(occurrence_id, f"copy_d{index}", extent, "spatial",
                                     extent_access_id=target_id, extent_dimension=index)
                for index, extent in enumerate(target_shape)
            )
            domain_id = self._add_domain(occurrence_id, axes, target_shape)
            arguments.extend(
                (
                    PrimitiveArgument("source", "read", semantic_fact_ids=(source_id,)),
                    PrimitiveArgument(
                        "destination", "write", semantic_fact_ids=(target_id,)
                    ),
                )
            )
            kind = "copy"
        elif name == "tl.tileop.atomicadd":
            # Only ordinary relaxed tile atomics share the reviewed cost/effect
            # contract. TMA reduction and stronger ordering need their own
            # synchronization semantics, not a silent ordinary-atomic alias.
            annotations = built.annotations
            for option in ("use_tma", "memory_order"):
                raw = annotations.get(option) if annotations is not None else None
                if raw is not None and ir_value(raw) != 0:
                    raise ValueError(f"unsupported tile atomic option: {option}={raw}")
            # v0.1.12 AtomicAdd builder: src/src_value first, dst second.
            # Python T.atomic_add(dst, value) has the opposite public order.
            # The destination tile owns the logical domain, never block threads.
            if built.src is not None:
                source_id, _ = self._region_access(
                    occurrence_id, built.src, built.src_range, "read", use_path="tileop.source.region"
                )
                access_ids.append(source_id)
                arguments.append(PrimitiveArgument(
                    "source", "read", semantic_fact_ids=(source_id,)
                ))
            else:
                value_id = self._expression(built.src_value, occurrence_id, use_path="tileop.source.value")
                arguments.append(PrimitiveArgument(
                    "value", "value", value_expr_ids=(value_id,)
                ))
            target_id, target_shape = self._region_access(
                occurrence_id, built.dst, built.dst_range, "atomic", use_path="tileop.destination.region"
            )
            access_ids.append(target_id)
            arguments.append(PrimitiveArgument(
                "destination", "read_write", semantic_fact_ids=(target_id,)
            ))
            axes = tuple(
                self._primitive_axis(
                    occurrence_id, f"atomic_d{index}", extent, "spatial",
                    extent_access_id=target_id, extent_dimension=index,
                )
                for index, extent in enumerate(target_shape)
            )
            domain_id = self._add_domain(occurrence_id, axes, target_shape)
            kind = "atomic"
        elif name == "tl.tileop.fill":
            target_id, target_shape = self._region_access(
                occurrence_id, built.dst, built.region, "write", use_path="tileop.destination.region"
            )
            access_ids.append(target_id)
            axes = tuple(
                self._primitive_axis(occurrence_id, f"fill_d{index}", extent, "spatial",
                                     extent_access_id=target_id, extent_dimension=index)
                for index, extent in enumerate(target_shape)
            )
            domain_id = self._add_domain(occurrence_id, axes, target_shape)
            arguments.extend(
                (
                    PrimitiveArgument(
                        "destination", "write", semantic_fact_ids=(target_id,)
                    ),
                    PrimitiveArgument("value", "value", literal=_scalar(built.value)),
                )
            )
            kind = "fill"
            side_effect = "write"
        elif name in {"tl.tileop.gemm", "tl.tileop.wgmma_gemm"}:
            clear_value = ir_value(built.clearAccum)
            clear_accum = (bool(clear_value) if type(clear_value) in {bool, int}
                           and clear_value in (0, 1) else None)
            clear_expressions = (() if clear_accum is not None else
                                 (self._expression(built.clearAccum, occurrence_id, use_path="tileop.clearAccum"),))
            lhs_id, _lhs_shape = self._region_access(
                occurrence_id, built.a, built.aRegion.region, "read", use_path="tileop.lhs.region"
            )
            rhs_id, _rhs_shape = self._region_access(
                occurrence_id, built.b, built.bRegion.region, "read", use_path="tileop.rhs.region"
            )
            accumulator_id, _accumulator_shape = self._region_access(
                occurrence_id,
                built.c,
                built.cRegion.region,
                "write" if clear_accum is True else "read_write",
                use_path="tileop.accumulator.region",
            )
            access_ids.extend((lhs_id, rhs_id, accumulator_id))
            m, n, k = (int(ir_value(item)) for item in (built.m, built.n, built.k))
            axes = (
                self._primitive_axis(occurrence_id, "m", m, "spatial"),
                self._primitive_axis(occurrence_id, "n", n, "spatial"),
                self._primitive_axis(occurrence_id, "k", k, "reduction"),
            )
            domain_id = self._add_domain(occurrence_id, axes, (m, n, k))
            arguments.extend(
                (
                    PrimitiveArgument("lhs", "read", semantic_fact_ids=(lhs_id,)),
                    PrimitiveArgument("rhs", "read", semantic_fact_ids=(rhs_id,)),
                    PrimitiveArgument(
                        "accumulator",
                        "write" if clear_accum is True else "read_write",
                        semantic_fact_ids=(accumulator_id,),
                    ),
                    PrimitiveArgument("m", "extent", literal=m),
                    PrimitiveArgument("n", "extent", literal=n),
                    PrimitiveArgument("k", "extent", literal=k),
                    PrimitiveArgument(
                        "transpose_a", "layout", literal=bool(ir_value(built.transA))
                    ),
                    PrimitiveArgument(
                        "transpose_b", "layout", literal=bool(ir_value(built.transB))
                    ),
                    PrimitiveArgument(
                        "mma_variant",
                        "instruction_family_intent",
                        literal=(
                            "tcgen05"
                            if bool(ir_value(built.isTcgen05))
                            else "wgmma"
                            if bool(ir_value(built.isWgmma))
                            else "generic"
                        ),
                    ),
                    PrimitiveArgument("clear_accum", "control", value_expr_ids=clear_expressions,
                                      literal=clear_accum),
                )
            )
            kind = "contraction"
            try:
                from tvm.target import Target

                from tilesight_for_tilelang.model.frontend.compat import select_gemm_instruction, semantic_cuda_arch

                thread_axes = tuple(
                    item
                    for item in self.axes
                    if item.kind == "thread_binding"
                    and item.binding_tag is not None
                    and item.binding_tag.startswith("threadIdx.")
                )
                if not thread_axes or not all(
                    type(item.extent) is int for item in thread_axes
                ):
                    raise ValueError("semantic thread count is unresolved")
                thread_count = prod(int(item.extent) for item in thread_axes)
                target_arch = semantic_cuda_arch(self.snapshot.provenance.target_arch)
                target = Target({"kind": "cuda", "arch": target_arch})
                instruction = select_gemm_instruction(built, thread_count, target)
                m_partitions, n_partitions = built.policy.compute_warp_partition(
                    m,
                    n,
                    thread_count,
                    target,
                    instruction,
                )
                warp_tile = _positive_mma_warp_tile(
                    m,
                    n,
                    k,
                    int(m_partitions),
                    int(n_partitions),
                )
                self.mma_policy_candidates[occurrence_id] = (
                    instruction,
                    warp_tile,
                    thread_count,
                    tuple(item.id for item in thread_axes),
                )
            except Exception as error:  # noqa: BLE001 - TileLang policy boundary
                self.diagnostics.append(
                    Diagnostic(
                        code="VNEXT_MMA_LOWERING_POLICY_UNRESOLVED",
                        severity="warning",
                        message=(
                            "TileLang lowering policy could not select an MMA instruction/warp tile: "
                            f"{error}"
                        ),
                        source_path=self.occurrence_paths[occurrence_id],
                        category="unsupported",
                        stage="semantic_derive",
                        boundary="adapter.semantic.lowering_policy",
                    )
                )
        else:
            source_id, source_shape = self._region_access(
                occurrence_id, built.src, built.srcRegion.region, "read", use_path="tileop.source.region"
            )
            clear = bool(ir_value(built.clear))
            target_id, _target_shape = self._region_access(
                occurrence_id,
                built.dst,
                built.dstRegion.region,
                "write" if clear else "read_write",
                use_path="tileop.destination.region",
            )
            access_ids.extend((source_id, target_id))
            reduction_dimension = int(ir_value(built.dim))
            reduction_type = int(ir_value(built.type.type))
            axes = tuple(
                self._primitive_axis(
                    occurrence_id,
                    f"reduce_d{index}",
                    extent,
                    "reduction" if index == reduction_dimension else "spatial",
                    extent_access_id=source_id, extent_dimension=index,
                )
                for index, extent in enumerate(source_shape)
            )
            domain_id = self._add_domain(occurrence_id, axes, source_shape)
            arguments.extend(
                (
                    PrimitiveArgument("source", "read", semantic_fact_ids=(source_id,)),
                    PrimitiveArgument(
                        "destination",
                        "write" if clear else "read_write",
                        semantic_fact_ids=(target_id,),
                    ),
                    PrimitiveArgument("dimension", "axis", literal=reduction_dimension),
                    PrimitiveArgument(
                        "reducer",
                        "reduction_kind",
                        literal=_REDUCE_TYPES.get(
                            reduction_type, f"unknown_{reduction_type}"
                        ),
                    ),
                    PrimitiveArgument("clear", "control", literal=clear),
                )
            )
            kind = "reduction"
        return (
            kind,
            tuple(access_ids),
            domain_id,
            PrimitiveCallPayload(
                schema_id=f"tilelang.call/{name}/v1",
                call_identity=name,
                arguments=tuple(arguments),
            ),
            side_effect,
        )

    def _visit_evaluate(self, evaluate: Any) -> None:
        from tvm import tirx

        occurrence_id = self._occurrence(evaluate)
        value = evaluate.value
        if not isinstance(value, tirx.Call):
            value_id = self._expression(value, occurrence_id)
            operation_id = self._new_id("operation")
            operation = SemanticOperationFact(
                operation_id,
                self._stable_id("operation", occurrence_id, ("evaluate", value_id)),
                self._source(occurrence_id),
                (occurrence_id,),
                "arithmetic",
                "pending",
                self._active_domain(occurrence_id),
                (value_id,),
                side_effect_status="pure",
            )
            self.operations.append(operation)
            self._operation_region(occurrence_id, operation)
            return
        name = self._call_name(value)
        external_callee = None
        if name in _EXTERNAL_CALL_OPERATORS and value.args:
            candidate = _scalar(value.args[0])
            external_callee = candidate if type(candidate) is str else None
        registered_surface = resolve_tir_call_surface(value)
        if registered_surface is not None and shuffle_call_rule(name) is not None:
            # Preserve the shuffle node itself, not only statement arguments.
            value_id = self._expression(value, occurrence_id)
            operation_id = self._new_id("operation")
            operation = SemanticOperationFact(
                operation_id,
                self._stable_id("operation", occurrence_id, ("evaluate_shuffle", value_id)),
                self._source(occurrence_id), (occurrence_id,), "arithmetic", "pending",
                self._active_domain(occurrence_id), (value_id,),
                tuple(access.id for access in self.accesses
                      if occurrence_id in access.occurrence_ids),
                primitive_identity=name, call_identity=name, side_effect_status="pure",
                call_occurrence_id=self.call_id_by_result_expr[value_id],
            )
            self.operations.append(operation)
            self._operation_region(occurrence_id, operation)
            return
        registered_control = registered_surface is not None and set(
            registered_surface.effect_set
        ) <= {"control", "sync"}
        if name == "tl.tileop.region":
            self._record_call(
                value,
                occurrence_id,
                self._call_payload(value, occurrence_id),
            )
            return
        if (
            name in _CONTROL_CALLS
            or name in _PERSISTENT_BREAK_CALLS
            or registered_control
        ):
            if name in _PERSISTENT_BREAK_CALLS:
                kind = "persistent_break"
            elif name in _CONTROL_CALLS:
                kind = _CONTROL_CALLS[name]
            else:
                assert registered_surface is not None
                kind = "sync" if "sync" in registered_surface.effect_set else "token"
            token_ids = tuple(
                self._expression(
                    item,
                    occurrence_id,
                    disposition_state="decoded_control",
                    use_path=f"value.args[{position}]",
                )
                for position, item in enumerate(value.args)
            )
            self._record_call(
                value,
                occurrence_id,
                self._call_payload(
                    value,
                    occurrence_id,
                    expression_ids=tuple(token_ids),
                ),
            )
            loop_region_id = (
                next(
                    (
                        region_id
                        for region_id in reversed(self.region_stack)
                        if self.region_by_id[region_id].kind
                        in {"loop", "pipelined_loop", "persistent_loop"}
                    ),
                    None,
                )
                if kind == "persistent_break"
                else None
            )
            exit_condition_expr_id = None
            if kind == "persistent_break":
                exit_condition_expr_id = next(
                    (
                        self.region_by_id[region_id].predicate_expr_id
                        for region_id in reversed(self.region_stack)
                        if self.region_by_id[region_id].kind == "branch"
                        and self.region_by_id[region_id].predicate_expr_id is not None
                    ),
                    None,
                )
            control_region_id = self._new_region(
                occurrence_id,
                "operation",
                state="decoded_control",
            )
            control_id = self._new_id("control")
            control = ControlFact(
                control_id,
                self._stable_id(
                    "control", occurrence_id, (external_callee or name, token_ids)
                ),
                self._control_source(occurrence_id, value, external_callee or name),
                (occurrence_id,),
                kind,
                control_region_id,
                token_expr_ids=token_ids,
                condition_expr_id=(
                    exit_condition_expr_id if kind == "persistent_break" else None
                ),
                loop_region_id=loop_region_id,
                work_assignment_expr_id=None,
                side_effects_known=True,
                control_identity=external_callee or name,
            )
            self.controls.append(control)
            self.region_by_id[control_region_id].control_id = control_id
            self._own(occurrence_id, control_id, "decoded_control")
            if kind == "persistent_break" and loop_region_id is not None:
                # The call identity is historical; a break is not proof of a
                # persistent task-assignment loop. Preserve the original kind.
                for index, loop in enumerate(self.loops):
                    if loop.region_id == loop_region_id:
                        self.loops[index] = replace(
                            loop,
                            exit_control_ids=(*loop.exit_control_ids, control_id),
                        )
                        break
            return
        handler = get_semantic_tileop_handler(name)
        generic_surface = registered_surface
        # A registered call surface is already a semantic contract.  Tile-ops
        # with a richer handler still use it; registered extension tile-ops
        # fall back to the generic call/access representation instead of
        # becoming opaque merely because no TLOpBuilder adapter is needed.
        known_generic = generic_surface is not None and handler is None
        primitive_identity = name if handler is not None or known_generic else None
        opaque = handler is None and not known_generic
        known = None
        if handler is not None:
            try:
                known = self._known_tileop(value, occurrence_id)
            except Exception as error:  # noqa: BLE001 - registered extension boundary
                opaque = True
                primitive_identity = None
                self.diagnostics.append(
                    Diagnostic(
                        code="VNEXT_TILEOP_SEMANTIC_HANDLER_FAILED",
                        severity="warning",
                        message=f"Could not decode {name} through its TLOpBuilder: {error}",
                        source_path=self.occurrence_paths[occurrence_id],
                        category="unsupported",
                        stage="semantic_extract",
                        boundary="adapter.semantic.tileop_handler",
                    )
                )
            if known is None and not opaque:
                opaque = True
                primitive_identity = None
                self.diagnostics.append(
                    Diagnostic(
                        code="VNEXT_TILEOP_SEMANTIC_HANDLER_INVALID_RESULT",
                        severity="warning",
                        message=f"Semantic handler for {name} returned no typed result",
                        source_path=self.occurrence_paths[occurrence_id],
                        category="unsupported",
                        stage="semantic_extract",
                        boundary="adapter.semantic.tileop_handler",
                    )
                )
        elif name.startswith("tl.tileop.") and not known_generic:
            self.diagnostics.append(
                Diagnostic(
                    code="VNEXT_TILEOP_SEMANTIC_HANDLER_MISSING",
                    severity="warning",
                    message=f"No semantic handler is registered for {name}",
                    source_path=self.occurrence_paths[occurrence_id],
                    category="unsupported",
                    stage="semantic_extract",
                    boundary="adapter.semantic.tileop_handler",
                )
            )
        if known is None:
            if opaque or generic_surface is None:
                kind = "opaque"
            elif generic_surface.semantic_kind is not None:
                kind = generic_surface.semantic_kind
            elif set(generic_surface.effect_set) <= {
                "pure_arithmetic",
                "conversion",
                "sfu",
            }:
                kind = "elementwise"
            elif "atomic" in generic_surface.effect_set:
                kind = "atomic"
            else:
                kind = "memory"
            payload = self._call_payload(value, occurrence_id)
            access_ids = tuple(
                item.id
                for item in self.accesses
                if occurrence_id in item.occurrence_ids
            )
            domain_id = self._active_domain(occurrence_id)
            side_effect_status = (
                "unknown"
                if opaque or generic_surface is None
                else generic_surface.legacy_side_effect_status
            )
        else:
            kind, access_ids, domain_id, payload, side_effect_status = known
            if (
                kind == "primitive"
                and generic_surface is not None
                and set(generic_surface.effect_set)
                <= {"pure_arithmetic", "conversion", "sfu"}
            ):
                kind = generic_surface.semantic_kind or "elementwise"
        if name == "tirx.tvm_thread_allreduce":
            reducer, annotation_id = (
                self.reducer_scopes[-1] if self.reducer_scopes else ("unknown", None)
            )
            payload = replace(payload, arguments=(*payload.arguments, PrimitiveArgument(
                "reducer", "reduction_kind", literal=reducer,
                semantic_fact_ids=(() if annotation_id is None else (annotation_id,)),
            )))
        call_fact_id = self._record_call(value, occurrence_id, payload)
        operation_id = self._new_id("operation")
        operation = SemanticOperationFact(
            operation_id,
            self._stable_id("operation", occurrence_id, (name, access_ids)),
            self._source(occurrence_id),
            (occurrence_id,),
            kind,
            "pending",
            domain_id,
            access_ids=access_ids,
            primitive_identity=primitive_identity,
            call_identity=name,
            side_effect_status=side_effect_status,
            primitive_payload=payload,
            call_occurrence_id=call_fact_id,
        )
        self.operations.append(operation)
        self._operation_region(occurrence_id, operation, opaque=opaque)
        if opaque:
            self.diagnostics.append(
                Diagnostic(
                    code=(
                        "VNEXT_EXTERNAL_CALL_UNREGISTERED"
                        if name in _EXTERNAL_CALL_OPERATORS
                        else "VNEXT_UNKNOWN_STATEMENT_CALL_EFFECT"
                    ),
                    severity="warning",
                    message=f"Statement call {name} has no registered semantic effect",
                    source_path=self.occurrence_paths[occurrence_id],
                    category="unsupported",
                    stage="semantic_extract",
                    boundary="adapter.semantic.external_call"
                    if name in _EXTERNAL_CALL_OPERATORS
                    else "adapter.semantic.statement_call",
                )
            )

    def _final_regions(self) -> tuple[SemanticRegionFact, ...]:
        return tuple(
            SemanticRegionFact(
                item.id,
                item.stable_id,
                item.source,
                item.occurrence_ids,
                item.kind,
                item.parent_id,
                tuple(item.child_ids),
                item.loop_axis_id,
                item.predicate_expr_id,
                item.actor_hint,
                item.operation_id,
                item.control_id,
            )
            for item in self.region_drafts
        )

    def _extract_observed_carries(self) -> None:
        access_regions = {
            access_id: operation.region_id
            for operation in self.operations
            for access_id in operation.access_ids
        }
        state_buffer_ids = tuple(
            item.id
            for item in self.buffers
            if item.scope in {"scalar_state", "fragment"}
        )
        loop_indices = {item.id: index for index, item in enumerate(self.loops)}
        loop_by_id = {item.id: item for item in self.loops}
        endpoints = _select_state_carry_endpoints(
            state_buffer_ids=state_buffer_ids,
            loops=tuple((item.id, item.region_id) for item in self.loops),
            accesses=tuple(
                (item.id, item.buffer_id, item.access_kind, access_regions[item.id])
                for item in self.accesses
                if item.id in access_regions
            ),
            region_parents={item.id: item.parent_id for item in self.region_drafts},
        )
        for loop_id, buffer_id, source_write_ids, target_read_ids in endpoints:
            loop = loop_by_id[loop_id]
            state_access_ids = tuple(
                dict.fromkeys((*source_write_ids, *target_read_ids))
            )
            loop_index = loop_indices[loop.id]
            occurrence_id = loop.occurrence_ids[0]
            carry_id = self._new_id("carry")
            carry = SemanticStateCarryFact(
                carry_id,
                self._stable_id(
                    "carry",
                    occurrence_id,
                    (
                        loop.id,
                        buffer_id,
                        source_write_ids,
                        target_read_ids,
                    ),
                ),
                self._source(occurrence_id),
                (occurrence_id,),
                loop.id,
                state_access_ids,
                buffer_id,
                source_write_ids,
                target_read_ids,
            )
            self.carries.append(carry)
            self._own(occurrence_id, carry_id, "decoded_region_metadata")
            self.loops[loop_index] = replace(
                self.loops[loop_index],
                carry_ids=(*self.loops[loop_index].carry_ids, carry_id),
            )

    def extract(
        self,
    ) -> tuple[
        Any, tuple[DerivedEvidenceRecord, ...], tuple[CandidateScheduleAction, ...]
    ]:
        from tvm import tirx

        self._index_nodes()
        if not self.occurrence_ids:
            raise ValueError("semantic TIR body has an empty census")
        root_occurrence = self.occurrence_ids[0]
        root_region_id = self._new_region(root_occurrence, "kernel", parent_id=None)
        self.region_stack.append(root_region_id)
        self.region_by_id[root_region_id].source = replace(
            self.region_by_id[root_region_id].source,
            details={**dict(self.region_by_id[root_region_id].source.details),
                     "scalar_parameters": [
                         {"index": i, "name": _plain_string(p.name), "dtype": _plain_string(p.dtype)}
                         for i, p in enumerate(self.prim_func.params) if p not in self.prim_func.buffer_map
                     ]},
        )

        output_indices: set[int] = set()
        attrs = self.prim_func.attrs
        if attrs is not None and attrs.get("tilelang_out_idx") is not None:
            raw = [int(ir_value(item)) for item in attrs["tilelang_out_idx"]]
            size = len(self.prim_func.params)
            output_indices = {item if item >= 0 else size + item for item in raw}
        for index, param in enumerate(self.prim_func.params):
            if param in self.prim_func.buffer_map:
                parameter_buffer_id = self._add_buffer(
                    self.prim_func.buffer_map[param],
                    root_occurrence,
                    "output" if index in output_indices else "input",
                    allocation_origin="parameter",
                )
                parameter_buffer = self.prim_func.buffer_map[param]
                for position, fact in enumerate(self.buffers):
                    if fact.id == parameter_buffer_id:
                        self.buffers[position] = replace(fact, source=replace(fact.source, details={
                            **dict(fact.source.details), "parameter_index": index,
                        }))
                        break

        extractor = self

        class Visitor(tirx.functor.PyStmtExprVisitor):
            def visit_let_stmt_(self, op: Any) -> None:
                old_bindings = dict(extractor.bindings)
                extractor._visit_bind(op)
                previous = extractor.let_bindings.get(op.var)
                had_previous = op.var in extractor.let_bindings
                extractor.let_bindings[op.var] = extractor._bound_expression(op.value)
                try:
                    super().visit_let_stmt_(op)
                finally:
                    extractor.bindings = old_bindings
                    if had_previous:
                        extractor.let_bindings[op.var] = previous
                    else:
                        extractor.let_bindings.pop(op.var, None)

            def visit_sblock_realize_(self, op: Any) -> None:
                occurrence_id = extractor._occurrence(op)
                # SBlockRealize is the structural wrapper around the SBlock
                # that owns the native region. It is not a second executable
                # region and therefore must not duplicate the SBlock topology.
                if occurrence_id != root_occurrence:
                    extractor.states[occurrence_id] = "explicitly_non_executable"
                super().visit_sblock_realize_(op)

            def visit_bind_(self, op: Any) -> None:
                extractor._visit_bind(op)
                super().visit_bind_(op)

            def visit_seq_stmt_(self, op: Any) -> None:
                old_bindings = dict(extractor.bindings)
                occurrence_id = extractor._occurrence(op)
                region_id = extractor._new_region(occurrence_id, "sequence")
                extractor.region_stack.append(region_id)
                super().visit_seq_stmt_(op)
                extractor.region_stack.pop()
                extractor.bindings = old_bindings

            def visit_sblock_(self, op: Any) -> None:
                old_bindings = dict(extractor.bindings)
                occurrence_id = extractor._occurrence(op)
                region_id = extractor._new_region(occurrence_id, "native")
                for buffer in op.alloc_buffers:
                    extractor._add_buffer(buffer, occurrence_id, "workspace",
                                          allocation_origin="local_allocation")
                initializers = op.annotations.get("barrier_init")
                if initializers is not None:
                    ordered_initializers = []
                    for data, counts in initializers.items():
                        matches = [b for b in op.alloc_buffers if b.data.same_as(data)]
                        if len(matches) != 1:
                            raise ValueError("barrier_init must identify one allocated buffer")
                        buffer_id = extractor._add_buffer(matches[0], occurrence_id, "workspace")
                        ordered_initializers.append((buffer_id, counts))
                    for buffer_id, counts in sorted(ordered_initializers):
                        count_ids = tuple(extractor._expression(
                            value, occurrence_id, disposition_state="decoded_region_metadata",
                            use_path=f"annotations.barrier_init[{buffer_id}][{position}]",
                        ) for position, value in enumerate(counts))
                        annotation_id = extractor._new_id("annotation")
                        extractor.annotations.append(SemanticAnnotationFact(
                            annotation_id,
                            extractor._stable_id("annotation", occurrence_id,
                                                 ("tilelang.barrier_init.v1", buffer_id)),
                            extractor._source(occurrence_id), (occurrence_id,),
                            "tilelang.barrier_init.v1", target_fact_ids=(buffer_id,),
                            value_expr_ids=count_ids,
                        ))
                        extractor._own(occurrence_id, annotation_id, "decoded_region_metadata")
                extractor.region_stack.append(region_id)
                super().visit_sblock_(op)
                extractor.region_stack.pop()
                extractor.bindings = old_bindings

            def visit_if_then_else_(self, op: Any) -> None:
                occurrence_id = extractor._occurrence(op)
                condition_id = extractor._expression(
                    op.condition,
                    occurrence_id,
                    root_kind="predicate",
                    use_path="condition",
                    disposition_state="decoded_control",
                )
                branch_id = extractor._new_region(
                    occurrence_id,
                    "branch",
                    predicate_expr_id=condition_id,
                    state="decoded_control",
                )
                true_id = extractor._new_region(
                    occurrence_id,
                    "branch",
                    parent_id=branch_id,
                    predicate_expr_id=condition_id,
                    state="decoded_control",
                )
                false_id = None
                if op.else_case is not None:
                    false_id = extractor._new_region(
                        occurrence_id,
                        "branch",
                        parent_id=branch_id,
                        predicate_expr_id=condition_id,
                        state="decoded_control",
                    )
                control_id = extractor._new_id("control")
                control = ControlFact(
                    control_id,
                    extractor._stable_id(
                        "control", occurrence_id, ("conditional_branch", condition_id)
                    ),
                    extractor._source(occurrence_id),
                    (occurrence_id,),
                    "conditional_branch",
                    branch_id,
                    condition_expr_id=condition_id,
                    true_region_id=true_id,
                    false_region_id=false_id,
                    side_effects_known=True,
                    control_identity="tirx.IfThenElse",
                )
                extractor.controls.append(control)
                extractor.region_by_id[branch_id].control_id = control_id
                extractor._own(occurrence_id, control_id, "decoded_control")
                old_bindings = dict(extractor.bindings)
                extractor.region_stack.append(true_id)
                self.visit_stmt(op.then_case)
                extractor.region_stack.pop()
                extractor.bindings = dict(old_bindings)
                if op.else_case is not None and false_id is not None:
                    extractor.region_stack.append(false_id)
                    self.visit_stmt(op.else_case)
                    extractor.region_stack.pop()
                    extractor.bindings = old_bindings

            def visit_attr_stmt_(self, op: Any) -> None:
                occurrence_id = extractor._occurrence(op)
                key = _plain_string(op.attr_key)
                literal = _scalar(op.value)
                value_expr_ids = (
                    ()
                    if literal is not None
                    else (
                        extractor._expression(
                            op.value,
                            occurrence_id,
                            disposition_state="decoded_region_metadata",
                            use_path="attr.value",
                        ),
                    )
                )
                annotation_id = extractor._new_id("annotation")
                annotation = SemanticAnnotationFact(
                    annotation_id,
                    extractor._stable_id("annotation", occurrence_id, (key, literal)),
                    extractor._source(occurrence_id),
                    (occurrence_id,),
                    key,
                    target_fact_ids=(extractor.region_stack[-1],),
                    value_expr_ids=value_expr_ids,
                    literal=literal,
                )
                extractor.annotations.append(annotation)
                extractor._own(occurrence_id, annotation_id, "decoded_region_metadata")
                if key == "reduce_scope":
                    from tilesight_for_tilelang.model.semantics.thread_collective import reducer_kind

                    extractor.reducer_scopes.append((reducer_kind(op.node), annotation_id))
                    try:
                        super().visit_attr_stmt_(op)
                    finally:
                        extractor.reducer_scopes.pop()
                elif key == "async_scope":
                    from tilesight_for_tilelang.model.semantics.async_scope import ASYNC_SCOPE_OPERATIONS

                    first_operation = len(extractor.operations)
                    super().visit_attr_stmt_(op)
                    scoped = tuple(o.id for o in extractor.operations[first_operation:])
                    scope_id = extractor._new_id("annotation")
                    extractor.annotations.append(replace(annotation, id=scope_id,
                        stable_id=extractor._stable_id("annotation", occurrence_id, (ASYNC_SCOPE_OPERATIONS, scoped)),
                        key=ASYNC_SCOPE_OPERATIONS, target_fact_ids=scoped))
                    extractor._own(occurrence_id, scope_id, "decoded_region_metadata")
                else:
                    super().visit_attr_stmt_(op)

            def visit_for_(self, op: Any) -> None:
                occurrence_id = extractor._occurrence(op)
                bound_extent = extractor._bound_expression(op.extent)
                raw_kind = _FOR_KIND.get(int(op.kind), "unknown")
                thread_tag = (
                    _plain_string(op.thread_binding.thread_tag)
                    if op.thread_binding is not None
                    else None
                )
                axis_kind = (
                    "block_binding"
                    if thread_tag and thread_tag.startswith("blockIdx.")
                    else "thread_binding"
                    if thread_tag
                    else raw_kind
                )
                axis_id = extractor._new_id("axis")
                axis = SemanticAxisFact(
                    axis_id,
                    extractor._stable_id(
                        "axis",
                        occurrence_id,
                        (raw_kind, _extent(bound_extent), thread_tag),
                    ),
                    replace(
                        extractor._source(occurrence_id),
                        details={
                            "axis_min": _extent(extractor._bound_expression(op.min)),
                            "axis_min_expr_id": None if type(_extent(extractor._bound_expression(op.min))) is int else extractor._expression(
                                extractor._bound_expression(op.min), occurrence_id,
                                disposition_state="decoded_region_metadata",
                                use_path="min",
                            ),
                        },
                    ),
                    (occurrence_id,),
                    _plain_string(op.loop_var.name),
                    _extent(bound_extent),
                    axis_kind,
                    extractor.axis_stack[-1] if extractor.axis_stack else None,
                    thread_tag,
                )
                extractor.axes.append(axis)
                extractor._own(occurrence_id, axis_id, "decoded_region_metadata")
                annotations = {
                    _plain_string(key): _scalar(value)
                    for key, value in op.annotations.items()
                }
                stages = annotations.get("num_stages")
                pipelined = type(stages) is int and stages > 1
                region_kind = "pipelined_loop" if pipelined else "loop"
                region_id = extractor._new_region(
                    occurrence_id,
                    region_kind,
                    loop_axis_id=axis_id,
                )
                loop_id = extractor._new_id("loop")
                loop = SemanticLoopFact(
                    loop_id,
                    extractor._stable_id(
                        "loop",
                        occurrence_id,
                        (raw_kind, _extent(bound_extent), annotations),
                    ),
                    extractor._source(occurrence_id),
                    (occurrence_id,),
                    region_id,
                    axis_id,
                    "pipelined" if pipelined else "finite",
                    _extent(bound_extent)
                    if type(_extent(bound_extent)) is int
                    else None,
                    (
                        None
                        if type(_extent(bound_extent)) is int
                        else extractor._expression(
                            bound_extent,
                            occurrence_id,
                            disposition_state="decoded_region_metadata",
                            use_path="extent",
                        )
                    ),
                    stages if pipelined else None,
                    False,
                )
                extractor.loops.append(loop)
                extractor._own(occurrence_id, loop_id, "decoded_region_metadata")
                for key, value in annotations.items():
                    annotation_id = extractor._new_id("annotation")
                    annotation = SemanticAnnotationFact(
                        annotation_id,
                        extractor._stable_id("annotation", occurrence_id, (key, value)),
                        extractor._source(occurrence_id),
                        (occurrence_id,),
                        key,
                        target_fact_ids=(loop_id, region_id),
                        literal=value,
                    )
                    extractor.annotations.append(annotation)
                    extractor._own(
                        occurrence_id, annotation_id, "decoded_region_metadata"
                    )
                extractor.region_stack.append(region_id)
                extractor.axis_stack.append(axis_id)
                old_axis_bindings = dict(extractor.axis_variable_bindings)
                extractor.axis_variable_bindings[op.loop_var] = axis_id
                if axis_kind in {"serial", "parallel", "vectorized", "unrolled"}:
                    extractor.logical_axis_stack.append(axis_id)
                old_bindings = dict(extractor.bindings)
                super().visit_for_(op)
                extractor.bindings = old_bindings
                if axis_kind in {"serial", "parallel", "vectorized", "unrolled"}:
                    extractor.logical_axis_stack.pop()
                extractor.axis_stack.pop()
                extractor.axis_variable_bindings = old_axis_bindings
                extractor.region_stack.pop()

            def visit_buffer_store_(self, op: Any) -> None:
                extractor._visit_buffer_store(op)
                super().visit_buffer_store_(op)

            def visit_evaluate_(self, op: Any) -> None:
                extractor._visit_evaluate(op)
                super().visit_evaluate_(op)

        def visit_position(visitor: Any, node: Any, recurse: Any) -> None:
            if not isinstance(node, tirx.Stmt):
                # Expressions are interpreted explicitly with their use path;
                # default recursion here would only revisit the same DAG.
                return
            with extractor.statement_cursor.enter() as path:
                previous = extractor.active_statement
                extractor.active_statement = extractor.occurrence_index.statement(path, node)
                try:
                    recurse()
                finally:
                    extractor.active_statement = previous

        typed_visitor(Visitor, visit_position)().visit_stmt(self.prim_func.body)
        self._finalize_undecided_occurrences()
        self.region_stack.pop()
        self._extract_observed_carries()

        thread_extents: dict[str, int | str] = {}
        for axis in self.axes:
            if axis.kind in {"thread_binding", "block_binding"}:
                for occurrence_id in axis.occurrence_ids:
                    record = self.census.occurrences[
                        self.occurrence_ids.index(occurrence_id)
                    ]
                    tag = record.field_summary.get("thread_tag")
                    if type(tag) is str:
                        thread_extents[tag] = axis.extent
        launch_occurrences = tuple(
            occurrence_id
            for axis in self.axes
            if axis.kind in {"thread_binding", "block_binding"}
            for occurrence_id in axis.occurrence_ids
        ) or (root_occurrence,)
        launch_id = self._new_id("launch")
        launch = SemanticLaunchFact(
            launch_id,
            self._stable_id("launch", launch_occurrences[0], thread_extents),
            self._source(launch_occurrences[0]),
            launch_occurrences,
            tuple(thread_extents.get(f"blockIdx.{axis}", 1) for axis in "xyz"),
            tuple(thread_extents.get(f"threadIdx.{axis}", 1) for axis in "xyz"),
        )
        for occurrence_id in launch_occurrences:
            self._own(occurrence_id, launch_id, "decoded_region_metadata")

        regions = self._final_regions()
        has_opaque = any(item.kind == "opaque" for item in self.operations)
        has_unknown = any(
            item.expression_class == "unknown" for item in self.expressions
        )
        coverage_state = "partial" if has_opaque or has_unknown else "complete"
        dispositions = tuple(
            OccurrenceDisposition(
                occurrence_id,
                self.occurrence_paths[occurrence_id],
                self.states[occurrence_id],
                tuple(self.owned[occurrence_id]),
            )
            for occurrence_id in self.occurrence_ids
        )
        from tilesight_for_tilelang.vnext_schema import KernelPlan

        plan = KernelPlan(
            VNEXT_SCHEMA_VERSION,
            self.kernel_id,
            root_region_id,
            axes=tuple(self.axes),
            buffers=tuple(self.buffers),
            launch=launch,
            expressions=tuple(self.expressions),
            variable_definitions=tuple(self.variable_definitions),
            calls=tuple(self.calls),
            accesses=tuple(self.accesses),
            domains=tuple(self.domains),
            annotations=tuple(self.annotations),
            operations=tuple(self.operations),
            controls=tuple(self.controls),
            regions=regions,
            loops=tuple(self.loops),
            carries=tuple(self.carries),
            census_occurrence_ids=self.occurrence_ids,
            dispositions=dispositions,
            coverage_state=coverage_state,
            diagnostics=tuple(self.diagnostics),
        )
        derived = self._derive(plan)
        actions = self._actions(plan, derived)
        return plan, derived, actions

    def _derive(self, plan: Any) -> tuple[DerivedEvidenceRecord, ...]:
        evidence: list[DerivedEvidenceRecord] = []
        from tilesight_for_tilelang.model.queries.values import SemanticValueIndex

        values = SemanticValueIndex(plan)
        for op in plan.operations:
            if op.id in values.unused_definition_operation_ids():
                continue
            for owner in values.required_owner_operations(op.id):
                evidence.append(
                    DerivedEvidenceRecord(
                        self._new_id("evidence"),
                        "tilelang.variable_dependency",
                        "1",
                        (owner, op.id),
                        DependencyDerivationEvidence(
                            (owner,), (op.id,), "read_after_write", 0, "exact"
                        ),
                        1.0,
                    )
                )
        domains = {item.id: item for item in plan.domains}
        for control in plan.controls:
            for owner in values.owner_operations_for_roots(
                values.control_roots(control)
            ):
                evidence.append(
                    DerivedEvidenceRecord(
                        self._new_id("evidence"),
                        "tilelang.variable_control_dependency",
                        "1",
                        (owner, control.id),
                        DependencyDerivationEvidence(
                            (owner,), (control.id,), "control", 0, "exact"
                        ),
                        1.0,
                    )
                )
        for access in plan.accesses:
            payload = AccessCanonicalizationEvidence(
                access.id,
                access.buffer_id,
                access.index_root_ids,
                "exact",
            )
            evidence.append(
                DerivedEvidenceRecord(
                    self._new_id("evidence"),
                    "tilelang.access_canonicalizer",
                    "1",
                    (access.id, access.buffer_id, *access.index_root_ids),
                    payload,
                    1.0,
                )
            )
        for operation in plan.operations:
            domain = domains.get(operation.domain_id)
            if domain is not None and domain.shape:
                if any(type(item) is int and item <= 0 for item in domain.shape):
                    # A statically zero-trip/native region remains in the
                    # semantic tree but does not claim positive work evidence.
                    continue
                if all(type(item) is int for item in domain.shape):
                    count: int | str = prod(domain.shape)
                    status = "exact"
                else:
                    count = "*".join(str(item) for item in domain.shape)
                    status = "symbolic"
                payload = LogicalMultiplicityEvidence(
                    domain.shape,
                    count,
                    (operation.id,),
                    domain.axis_ids,
                    status,
                )
                evidence.append(
                    DerivedEvidenceRecord(
                        self._new_id("evidence"),
                        "tilelang.logical_multiplicity",
                        "1",
                        (operation.id, *domain.axis_ids),
                        payload,
                        1.0,
                    )
                )
            if operation.kind == "contraction" and domain is not None:
                read_ids = tuple(
                    item.id
                    for item in plan.accesses
                    if item.id in operation.access_ids and item.access_kind == "read"
                )
                write_ids = tuple(
                    item.id
                    for item in plan.accesses
                    if item.id in operation.access_ids
                    and item.access_kind in {"write", "read_write"}
                )
                if len(domain.axis_ids) >= 2:
                    payload = ContractionDomainEvidence(
                        operation.id,
                        read_ids,
                        write_ids,
                        (),
                        domain.axis_ids[:-1],
                        domain.axis_ids[-1:],
                        "exact",
                    )
                    evidence.append(
                        DerivedEvidenceRecord(
                            self._new_id("evidence"),
                            "tilelang.contraction_domain",
                            "1",
                            (
                                operation.id,
                                *read_ids,
                                *write_ids,
                                *domain.axis_ids,
                            ),
                            payload,
                            1.0,
                        )
                    )
                policy = next(
                    (
                        self.mma_policy_candidates[item]
                        for item in operation.occurrence_ids
                        if item in self.mma_policy_candidates
                    ),
                    None,
                )
                if policy is not None:
                    instruction, warp_tile, thread_count, thread_axis_ids = policy
                    from tilesight_for_tilelang.model.frontend.compat import semantic_cuda_arch

                    payload = MmaLoweringPolicyEvidence(
                        operation.id,
                        thread_axis_ids,
                        semantic_cuda_arch(self.snapshot.provenance.target_arch),
                        instruction,
                        warp_tile,
                        thread_count,
                        "exact",
                    )
                    evidence.append(
                        DerivedEvidenceRecord(
                            self._new_id("evidence"),
                            "tilelang.gemm_lowering_policy",
                            "1",
                            (operation.id, *thread_axis_ids),
                            payload,
                            1.0,
                        )
                    )
        expressions = {item.id: item for item in plan.expressions}
        regions = {item.id: item for item in plan.regions}
        for control in plan.controls:
            if (
                control.control_identity != "tl.set_max_nreg"
                or len(control.token_expr_ids) < 2
            ):
                continue
            mode_expression = expressions.get(control.token_expr_ids[1])
            mode = None if mode_expression is None else mode_expression.literal
            role = "producer" if mode == 0 else "consumer" if mode == 1 else None
            if role is None:
                continue
            target_region_id = regions[control.region_id].parent_id
            while (
                target_region_id is not None
                and regions[target_region_id].kind != "branch"
            ):
                target_region_id = regions[target_region_id].parent_id
            if target_region_id is None:
                continue
            evidence.append(
                DerivedEvidenceRecord(
                    self._new_id("evidence"),
                    "tilelang.register_policy_actor_candidate",
                    "1",
                    (control.id, target_region_id, control.token_expr_ids[1]),
                    ActorIntentEvidence(
                        target_region_id,
                        control.id,
                        control.token_expr_ids[1],
                        role,
                        "symbolic",
                    ),
                    0.75,
                )
            )
        return tuple(evidence)

    def _actions(
        self,
        plan: Any,
        derived: tuple[DerivedEvidenceRecord, ...],
    ) -> tuple[CandidateScheduleAction, ...]:
        from tilesight_for_tilelang.model.graph.access_relations import AccessUseIndex

        uses = AccessUseIndex(plan)
        from tilesight_for_tilelang.model.semantics.async_scope import async_scope_operations
        from tilesight_for_tilelang.model.semantics.catalog.async_copy import is_managed_async_copy
        scoped_copies, unsupported_scoped = async_scope_operations(plan)
        evidence_by_input: dict[str, list[str]] = defaultdict(list)
        for item in derived:
            for fact_id in item.input_fact_ids:
                evidence_by_input[fact_id].append(item.id)
        actions: list[CandidateScheduleAction] = []
        assigned_access_ids: set[str] = set()
        for operation in plan.operations:
            action_access_ids = tuple(dict.fromkeys((
                *operation.access_ids, *uses.uniquely_owned_access_ids(operation.id),
            )))
            assigned_access_ids.update(action_access_ids)
            surface = resolve_call_surface(operation.call_identity or "")
            actions.append(
                CandidateScheduleAction(
                    self._new_id("action"),
                    (operation.region_id,),
                    operation_ids=(operation.id,),
                    access_ids=action_access_ids,
                    requested_completion_semantics=(
                        "unknown" if operation.id in unsupported_scoped else
                        "issue" if is_managed_async_copy(operation) or operation.id in scoped_copies or surface is not None and surface.synchronization_protocol
                        in {"tma_submit", "wgmma_submit_group", "cp_async_submit_group"} else "synchronous"
                    ),
                    evidence_ids=tuple(evidence_by_input.get(operation.id, ())),
                    producer_id="tilelang.semantic_action_classifier",
                    producer_version="1",
                )
            )
        for control in plan.controls:
            control_access_ids = tuple(
                access.id
                for access in plan.accesses
                if access.id not in assigned_access_ids
                and uses.owner_ids(access.id) == (control.id,)
            )
            assigned_access_ids.update(control_access_ids)
            actions.append(
                CandidateScheduleAction(
                    self._new_id("action"),
                    (control.region_id,),
                    access_ids=control_access_ids,
                    control_ids=(control.id,),
                    requested_completion_semantics=(
                        "barrier_completion"
                        if control.kind in {"barrier", "wait", "sync"}
                        else "synchronous"
                    ),
                    evidence_ids=tuple(evidence_by_input.get(control.id, ())),
                    producer_id="tilelang.semantic_action_classifier",
                    producer_version="1",
                )
            )
        for access in plan.accesses:
            if access.id in assigned_access_ids:
                continue
            actions.append(
                CandidateScheduleAction(
                    self._new_id("action"),
                    uses.regions(access.id),
                    access_ids=(access.id,),
                    requested_completion_semantics="synchronous",
                    evidence_ids=tuple(evidence_by_input.get(access.id, ())),
                    producer_id="tilelang.semantic_action_classifier",
                    producer_version="1",
                )
            )
        return tuple(actions)


@register_semantic_tileop_handler("tl.tileop.copy")
@register_semantic_tileop_handler("tl.tileop.tma_copy")
@register_semantic_tileop_handler("tl.tileop.fill")
@register_semantic_tileop_handler("tl.tileop.gemm")
@register_semantic_tileop_handler("tl.tileop.wgmma_gemm")
@register_semantic_tileop_handler("tl.tileop.reduce")
@register_semantic_tileop_handler("tl.tileop.atomicadd")
@register_semantic_tileop_handler("tl.tileop.async_copy")
def _decode_builtin_tileop(
    extractor: _SemanticExtractor,
    built: Any,
    occurrence_id: str,
    call_identity: str,
) -> tuple[str, tuple[str, ...], str | None, PrimitiveCallPayload, str]:
    """Route built-ins through the same public registry used by extensions."""

    return extractor._decode_builtin_tileop(built, occurrence_id, call_identity)


def extract_semantic_analysis_bundle(
    snapshot: IRSnapshot,
    census: CensusReport,
    *,
    kernel_id: str,
    extern_mode: Literal["audit", "strict"] = "audit",
    occurrence_index: OccurrenceIndex | None = None,
) -> AnalysisPlanBundle:
    """Build the Phase-1 semantic bundle from one concrete TIR/census pair."""

    plan, derived, actions = _SemanticExtractor(
        snapshot,
        census,
        kernel_id=kernel_id,
        extern_mode=extern_mode,
        occurrence_index=occurrence_index,
    ).extract()
    bundle = AnalysisPlanBundle(
        semantic=plan,
        derived_evidence=derived,
        candidate_actions=actions,
    )
    from tilesight_for_tilelang.vnext_schema import require_valid_vnext_bundle

    require_valid_vnext_bundle(bundle)
    return bundle
