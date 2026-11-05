"""Central neutral-program contracts, independent of traversal and emission."""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple


@dataclass(frozen=True)
class ThreadDomain:
    """One contiguous half-open physical thread interval, possibly empty."""

    start: int
    stop: int

    def __post_init__(self) -> None:
        if self.start < 0 or self.stop < self.start:
            raise ValueError("invalid thread domain [%s, %s)" % (self.start, self.stop))

    @property
    def empty(self) -> bool:
        return self.start == self.stop

    def intersect(self, start: int, stop: int) -> "ThreadDomain":
        lower = min(self.stop, max(self.start, start))
        upper = max(lower, min(self.stop, stop))
        return ThreadDomain(lower, upper)

    def without(self, other: "ThreadDomain") -> Tuple["ThreadDomain", ...]:
        selected = self.intersect(other.start, other.stop)
        if self.empty:
            return ()
        if selected.empty:
            return (self,)
        return tuple(domain for domain in (ThreadDomain(self.start, selected.start),
                                           ThreadDomain(selected.stop, self.stop)) if not domain.empty)


@dataclass(frozen=True)
class SourceRef:
    """A statement occurrence within one planned-IR snapshot, not a lowering ID."""

    path: Tuple[str, ...]
    span: Any = field(default=None, compare=False, repr=False)

    @property
    def node_id(self) -> str:
        return "stmt:" + "/".join(self.path)


@dataclass(frozen=True, eq=False)
class SymbolRecord:
    symbol_id: str
    variable: Any = field(repr=False)
    name: str
    dtype: str


@dataclass(frozen=True, eq=False)
class QueryReference:
    reference_id: str
    symbol_id: str
    definition_id: Optional[str]
    path: Tuple[str, ...]
    expression: Any = field(repr=False)
    kind: str = 'variable'


@dataclass(frozen=True, eq=False)
class QueryUse:
    use_id: str
    source: SourceRef
    operand: str
    expression: Any = field(repr=False)
    references: Tuple[QueryReference, ...] = ()


@dataclass(frozen=True, eq=False)
class QueryDefinition:
    definition_id: str
    source: SourceRef
    symbol_id: str
    kind: str
    value_use: Optional[str] = None
    condition_use: Optional[str] = None
    alternatives: Tuple[Tuple[str, Optional[str]], ...] = ()
    loop_source: Optional[SourceRef] = None
    target_view: Any = field(default=None, repr=False)
    single_cell_write: bool = False  # Inventory fact; not a global scalar interpretation.


@dataclass(frozen=True, eq=False)
class QueryCoordinate:
    symbol_id: str
    source: SourceRef
    kind: str  # loop | thread | cta
    physical_tag: Optional[str] = None


@dataclass(frozen=True, eq=False)
class QueryIndex:
    symbols: Tuple[SymbolRecord, ...]
    uses: Tuple[QueryUse, ...]
    definitions: Tuple[QueryDefinition, ...]
    loops: Tuple['StatementNode', ...] = field(default=(), repr=False)
    scenario: Optional['QueryScenario'] = None
    coordinates: Tuple[QueryCoordinate, ...] = ()


@dataclass(frozen=True)
class QueryScenario:
    """Explicit execution domains; no sibling/prefix inference is permitted."""
    domains: Tuple[Tuple[str, Optional[str]], ...] = (('root', None),)
    occurrences: Tuple[Tuple[Tuple[int, ...], str], ...] = ()
    choices: Tuple[Tuple[SourceRef, str, str], ...] = ()

    def choice(self, source, occurrence):
        domain = dict(self.occurrences).get(occurrence)
        parents = dict(self.domains)
        choices = {(s, d): arm for s, d, arm in self.choices}
        while domain is not None:
            if (source, domain) in choices:
                return choices[source, domain]
            domain = parents.get(domain)
        return None


@dataclass(frozen=True)
class ExpressionQuery:
    use_id: str
    stage: str = 'structure'  # Attribution only; never selects semantic rules.
    occurrence: Tuple[int, ...] = ()
    requested_form: str = 'symbolic'
    child_path: Tuple[str, ...] = ()  # Original path inside the indexed operand.
    ws_scope: Optional[SourceRef] = None  # Recognized region owning this demand.


@dataclass(frozen=True, eq=False)
class QueryResult:
    request: ExpressionQuery
    value: Any = field(repr=False)
    status: str  # constant | symbolic | runtime | unresolved
    reference_ids: Tuple[str, ...] = ()
    definition_ids: Tuple[str, ...] = ()
    reasons: Tuple[str, ...] = ()
    bounds: Optional[Tuple[int, int]] = None
    loop_summaries: Tuple['QueryLoopSummary', ...] = ()
    entry_facts: Tuple['QueryEntryFact', ...] = ()
    coordinate_ids: Tuple[str, ...] = ()
    attribution_complete: bool = False
    attribution_reasons: Tuple[str, ...] = ()
    # Value provenance excludes coordinates used only to address opaque data.
    # The original provenance above remains available to access consumers.
    value_coordinate_ids: Tuple[str, ...] = ()
    value_attribution_complete: bool = False
    value_attribution_reasons: Tuple[str, ...] = ()
    publications: Tuple['QueryPublication', ...] = ()
    loop_domain_facts: Tuple[str, ...] = ()


@dataclass(frozen=True)
class QueryLoopDomain:
    """P1 finite domain for one source loop in an exact WS task context."""
    fact_id: str
    ws_scope: SourceRef
    loop_source: SourceRef
    outer_coordinates: Tuple[Tuple[str, int], ...]
    minimum: int
    extent: int
    query_index: Any = field(default=None, compare=False, repr=False)


@dataclass(frozen=True)
class QueryPublication:
    definition_id: str
    source: SourceRef
    storage_symbol: str
    indices: Tuple[int, ...]
    rule: str
    value_status: str
    writer_bindings: Tuple[Tuple[str, int], ...] = ()
    examined_threads: int = 0
    reason: str = ''
    read_definition_id: Optional[str] = None
    read_reference_id: Optional[str] = None


@dataclass(frozen=True, eq=False)
class QueryEntryFact:
    """A caller's immutable scalar entry fact, not a source statement definition."""

    symbol_id: str
    view: Any = field(repr=False)
    value: Any = field(default=None, repr=False)
    reason: str = ''


@dataclass(frozen=True)
class QueryLoopSummary:
    definition_id: str
    loop_source: SourceRef
    kind: str
    initial: Optional[int]
    operand: Optional[int]
    final: Optional[int]
    iterations: int


@dataclass(frozen=True, eq=False)
class StructureQueryLog:
    """Immutable per-run query record; no global selected assignments."""

    index: QueryIndex
    root_uses: Tuple[str, ...] = ()
    results: Tuple[QueryResult, ...] = ()


@dataclass(frozen=True)
class CtaSwizzle:
    """A lexical TileLang dispatch attribute, not yet a launch-wide mapper.

    A decoded fact does not imply that its scope or integer geometry has been
    consumed. Source identity is retained through later projection.
    """

    mechanism: str
    panel_width: int
    source: SourceRef


@dataclass(frozen=True)
class CtaDispatch:
    """Consumed launch mapping; order follows official normalized work axes."""

    swizzle: CtaSwizzle
    physical_grid: Tuple[int, int, int]
    original_axes: Tuple[Tuple[str, str], ...]  # physical tag -> logical axis name
    work_axes: Tuple[str, ...]
    splits: Tuple[Tuple[str, Tuple[str, str, int]], ...]
    order: Tuple[Tuple[int, ...], ...] = field(repr=False)


@dataclass(frozen=True)
class StatementNode:
    """Structure and unevaluated facts; interpretation belongs to the visitor."""

    kind: str
    source: SourceRef
    statement: Any = field(compare=False, repr=False)
    attributes: Tuple[Tuple[str, Any], ...] = field(default=(), compare=False)
    children: Tuple[Tuple[str, "StatementNode"], ...] = ()

    def child(self, role: str) -> "StatementNode":
        for name, node in self.children:
            if name == role:
                return node
        raise KeyError("%s has no %s child" % (self.source.node_id, role))

    def attribute(self, name: str, default: Any = None) -> Any:
        return dict(self.attributes).get(name, default)


@dataclass(frozen=True, eq=False)
class ScopedExpr:
    """Captured at one scope entry, never a live query against later state."""

    original: Any = field(compare=False, repr=False)
    value: Any = field(compare=False, repr=False)
    scope: SourceRef
    definition_refs: Tuple[Any, ...] = field(default=(), compare=False, repr=False)
    protected_variables: Tuple[Any, ...] = field(default=(), compare=False, repr=False)
    status: str = 'unresolved'       # constant | symbolic | unresolved
    diagnostics: Tuple[str, ...] = ()
    query_ref: Optional[str] = None
    upper_bound: Optional['ExpressionUpperBound'] = None
    # Partial query expression for workload-only estimates. Never a value proof.
    partial_value: Any = field(default=None, compare=False, repr=False)

    @property
    def integer_value(self) -> Optional[int]:
        # Pure projection: no analyzer, range queries, or compiler imports.
        if self.status != 'constant':
            return None
        if type(self.value) is int:
            return self.value
        if type(self.value).__name__ == 'IntImm':
            return int(self.value)
        return None


@dataclass(frozen=True)
class ExpressionUpperBound:
    """An explicit finite cap over a position-resolved integer expression."""
    lower: int
    upper: int
    query_ref: str
    expression: str
    dtype: str
    rules: Tuple[str, ...] = ()
    reference_ids: Tuple[str, ...] = ()
    definition_ids: Tuple[str, ...] = ()


@dataclass(frozen=True, eq=False)
class LoopDomain:
    """Symbolic header; optional numeric facts are not body admission rules."""

    source: SourceRef
    variable: Any = field(compare=False, repr=False)
    minimum: ScopedExpr
    extent: ScopedExpr
    execution: str
    physical_tag: Optional[str] = None

    @property
    def numeric_minimum(self) -> Optional[int]:
        return self.minimum.integer_value

    @property
    def numeric_extent(self) -> Optional[int]:
        return self.extent.integer_value


@dataclass(frozen=True)
class ExecutionAxis:
    source: SourceRef
    variable: Any = field(compare=False, repr=False)
    start: int
    extent: int
    execution: str                 # serial_element, parallel_element, temporal, thread, coherent_parameter
    physical_tag: Optional[str] = None


@dataclass(frozen=True, eq=False)
class ExpressionSnapshot:
    """Detached tables; mutable analyzers are rebuilt only as private scratch."""

    tables: Tuple[Tuple[str, Tuple[Tuple[Any, Any], ...]], ...]
    sets: Tuple[Tuple[str, frozenset], ...]


@dataclass(frozen=True, eq=False)
class ContextSnapshot:
    scope: SourceRef
    expressions: ExpressionSnapshot
    axes: Tuple[LoopDomain, ...] = ()
    predicates: Tuple[ScopedExpr, ...] = ()
    empty: bool = False
    diagnostics: Tuple[str, ...] = ()
    participation_reasons: Tuple[str, ...] = ()
    participants: Any = field(default=None, compare=False)
    ws_scope: Optional[SourceRef] = None


@dataclass(frozen=True, eq=False)
class BranchFact:
    condition: ScopedExpr
    classification: str       # uniform | participant_partition | unresolved


@dataclass(frozen=True, eq=False)
class ParticipationFact:
    """A thread-domain split, not a selectable control-flow alternative.

    Each child carries the positive/negative predicate in its context. Unknown
    membership does not invalidate the tree or authorize dropping either child.
    """
    condition: ScopedExpr
    classification: str
    diagnostics: Tuple[str, ...] = ()


@dataclass(frozen=True, eq=False)
class ExecutionConditionFact:
    """Guarded alternatives; not sequential arms or inferred WS roles."""
    condition: ScopedExpr
    coordinate_ids: Tuple[str, ...]
    coordinate_kinds: Tuple[str, ...]
    attribution_complete: bool
    diagnostics: Tuple[str, ...] = ()
    classification: str = 'execution_condition'


@dataclass(frozen=True, eq=False)
class ContextNode:
    kind: str
    source: SourceRef
    occurrence: Tuple[int, ...]
    context: ContextSnapshot
    children: Tuple[Tuple[str, 'ContextNode'], ...] = ()
    syntax: Optional[StatementNode] = field(default=None, repr=False)
    loop: Optional[LoopDomain] = None
    branch: Optional[BranchFact] = None
    binding: Optional[ScopedExpr] = None
    diagnostics: Tuple[str, ...] = ()
    status: str = 'interpreted'  # interpreted | inactive | unknown_context
    participation: Optional[ParticipationFact] = None
    execution_condition: Optional[ExecutionConditionFact] = None
    # Typed WS scope metadata references this owning tree; never copies operations.
    ws: Any = field(default=None, compare=False)
    declaration_participants: Any = field(default=None, compare=False)

    @property
    def domain_fact(self):
        """Shared consumer view; selected trees have no control BranchFact."""
        if self.execution_condition is not None:
            return self.execution_condition
        return self.participation if self.participation is not None else self.branch


@dataclass(frozen=True, eq=False)
class IdempotentExitSummary:
    """Constant-RHS min/max exit fact, never a representative-body value."""

    loop: SourceRef
    store: SourceRef
    buffer: Any = field(compare=False, repr=False)
    operator: str
    initial: int
    rhs: int
    final: int


@dataclass(frozen=True, eq=False)
class WSStructureGroup:
    """Role partitions under one compiler marker, not a flattened actor list."""

    marker: SourceRef
    marker_occurrence: Tuple[int, ...]
    partitions: Tuple[ContextNode, ...]
    common: Tuple[ContextNode, ...]


@dataclass(frozen=True)
class EffectiveDomain:
    """An occurrence snapshot. Consumers must not mutate the expression engine."""

    expression_context: Any = field(compare=False, repr=False)
    axes: Tuple[ExecutionAxis, ...] = ()
    predicates: Tuple[Any, ...] = field(default=(), compare=False, repr=False)
    empty: bool = False
    gaps: Tuple[str, ...] = ()
    selections: Tuple["SelectorBinding", ...] = ()


@dataclass(frozen=True)
class DomainMeasure:
    """Per-iteration cardinalities, not dependency or vocabulary completeness."""

    domain: EffectiveDomain = field(compare=False)
    logical_elements: Optional[int]
    physical_threads: Optional[int]
    gaps: Tuple[str, ...] = ()


@dataclass(frozen=True)
class WorkMeasure:
    """Explicit unscaled scalar units or an exactly domain-owned aggregate."""

    measure: DomainMeasure
    basis: str
    units: Any
    value: Any = None
    gaps: Tuple[str, ...] = ()
    unit_domain: Optional[EffectiveDomain] = field(default=None, compare=False)


@dataclass(frozen=True)
class DomainPartition:
    """Disjoint exact boxes, or the unchanged conditional domain when unresolved."""

    domains: Tuple[EffectiveDomain, ...] = ()
    unresolved: Tuple[EffectiveDomain, ...] = ()

    @property
    def complete(self) -> bool:
        return not self.unresolved


@dataclass(frozen=True)
class OccurrenceOrder:
    kind: str                     # sequence, serial, parallel, choice
    scope: SourceRef
    value: Any = field(compare=False)


@dataclass(frozen=True)
class SelectorBinding:
    """One dependent coordinate replacing a finite, single-selected loop."""

    source: SourceRef
    variable: Any = field(compare=False, repr=False)
    start: int
    extent: int
    value: Any = field(compare=False)


@dataclass(frozen=True)
class BindingOutput:
    variable: Any = field(compare=False, repr=False)
    definition: Any = field(compare=False, repr=False)


@dataclass(frozen=True)
class RecursiveNode:
    """Structured products, not a new flattened execution history."""

    kind: str
    source: SourceRef
    domain: EffectiveDomain = field(compare=False)
    children: Tuple[Tuple[str, "RecursiveNode"], ...] = ()
    products: Tuple[Any, ...] = field(default=(), compare=False)
    order: Tuple[OccurrenceOrder, ...] = field(default=(), compare=False)
    gaps: Tuple[str, ...] = ()
    measure: Optional[DomainMeasure] = None
    syntax: Optional[StatementNode] = field(default=None, compare=False, repr=False)
    selection: Optional[SelectorBinding] = None
    aggregate_basis: str = ""
    interpretation_status: str = "retained"
    binding_output: Optional[BindingOutput] = field(default=None, compare=False)
    introduced_axis: Optional[ExecutionAxis] = field(default=None, compare=False)
    product_keys: Tuple[Tuple[int, int], ...] = ()
    event_ids: Tuple[int, ...] = ()
    cta_swizzle: Optional[CtaSwizzle] = None


@dataclass(frozen=True)
class StructureIssue:
    source: SourceRef
    reason: str
    status: str
    occurrence: Tuple[int, ...] = ()
    category: str = 'structure_context'


@dataclass(frozen=True)
class ThreadPartitionFact:
    """Structural branch classification, not a producer/consumer dependency."""

    source: SourceRef
    status: str                       # thread_partition / uniform / unresolved
    compiler_ws_scope: Optional[SourceRef] = None
    roles: Tuple[Tuple[str, SourceRef], ...] = ()
    occurrence: Tuple[int, ...] = ()


@dataclass(frozen=True)
class IssuerScope:
    """Structural issuer identity; neither a hardware resource nor a serial actor."""

    scope_id: str
    kind: str                 # cta_default | thread_subset | conditional
    parent_ref: Optional[str]
    source: SourceRef
    occurrence: Tuple[int, ...]
    context_ref: str


@dataclass(frozen=True)
class IssuerBinding:
    """One contextual occurrence; participation is owned by its ContextSnapshot."""

    source: SourceRef
    occurrence: Tuple[int, ...]
    issuer_ref: Optional[str]
    context_ref: str
    status: str               # bound | conditional | inactive | unresolved_context


@dataclass(frozen=True)
class IssuerAnalysis:
    scopes: Tuple[IssuerScope, ...] = ()
    bindings: Tuple[IssuerBinding, ...] = ()


@dataclass(frozen=True)
class StructureResult:
    """Syntax, operation operands and context; no work/dependency products."""

    raw_root: StatementNode
    normalized_root: ContextNode
    partitions: Tuple[ThreadPartitionFact, ...] = ()
    issues: Tuple[StructureIssue, ...] = ()
    retained_sources: Tuple[SourceRef, ...] = ()
    missing_sources: Tuple[SourceRef, ...] = ()
    ws_groups: Tuple[WSStructureGroup, ...] = ()
    issuers: Optional[IssuerAnalysis] = None
    queries: Optional[StructureQueryLog] = None
    operation_sites: Tuple['OperationSite', ...] = ()
    compiler_layout_facts: tuple = field(default=(), compare=False, repr=False)
    traversal_root: Optional[StatementNode] = field(default=None, compare=False, repr=False)
    topology_records: tuple = ()

    @property
    def coverage_status(self) -> str:
        return 'limited' if self.issues or self.retained_sources or self.missing_sources else 'complete'


@dataclass(frozen=True)
class BranchSelection:
    source: SourceRef
    occurrence: Tuple[int, ...]
    domain: str
    condition_use: str
    condition: str
    arm: str
    basis: str
    coordinate_ids: Tuple[str, ...] = ()
    attribution_complete: bool = False
    attribution_reasons: Tuple[str, ...] = ()
    representative_bindings: tuple = ()
    representative_condition: Optional[str] = None


@dataclass(frozen=True)
class PlacementTransition:
    """Traversal-owned placement edge; never inferred from normalized paths."""

    source: SourceRef
    current_occurrence: Tuple[int, ...]
    current_route: tuple
    placement_role: str
    parent_occurrence: Optional[Tuple[int, ...]] = None
    parent_route: Optional[tuple] = None
    transformation: str = 'initial_selection'
    domain_relation: str = 'retained'
    diagnostics: Tuple[str, ...] = ()
    domain_box: Tuple[Tuple[str, int, int], ...] = ()


@dataclass(frozen=True)
class OperationLineageStep:
    transformation: str
    input_placement: Optional[str]
    output_placement: str


@dataclass(frozen=True)
class OperationProjection:
    current_operation_id: str
    parent_operation_id: Optional[str]
    workload_ref: Optional[str]
    current_placement: str
    parent_placement: Optional[str]
    current_domain_ref: str
    parent_domain_ref: Optional[str]
    transformation: str
    domain_relation: str
    charging_relation: str
    charge_ref: Optional[str] = None
    lineage: Tuple[OperationLineageStep, ...] = ()
    diagnostics: Tuple[str, ...] = ()


@dataclass(frozen=True)
class SelectedStructureResult(StructureResult):
    original: Optional[StructureResult] = field(default=None, repr=False, compare=False)
    selections: Tuple[BranchSelection, ...] = ()
    policy: str = 'first'
    exclusions: Tuple[Tuple[SourceRef, Tuple[int, ...], str], ...] = ()
    normalization_projection: Tuple[Tuple[SourceRef, Tuple[int, ...], str], ...] = ()
    coordinate_bindings: Tuple[Tuple[str, int], ...] = ()
    placement_transitions: Tuple[PlacementTransition, ...] = ()
    operation_projections: Tuple[OperationProjection, ...] = ()


@dataclass(frozen=True)
class LocalWorkFormula:
    """Mathematical work arithmetic, not finite-width source evaluation."""
    operator: str
    operands: Tuple[Any, ...]


@dataclass(frozen=True)
class WorkGuard:
    kind: str
    operand: str
    path: Tuple[str, ...] = ()
    polarity: Optional[bool] = None


@dataclass(frozen=True)
class OperandLocation:
    """Path inside an indexed operand at the owning operation's source statement."""
    operand: str
    child_path: Tuple[str, ...] = ()


@dataclass(frozen=True, eq=False)
class AccessEffect:
    """An effect on one operand's geometry, conditional on an original selector."""
    mode: str
    selector: Any = field(default=None, compare=False)
    selector_location: Optional[OperandLocation] = None
    polarity: bool = True


@dataclass(frozen=True, eq=False)
class AccessDescription:
    """Unsolved operand geometry. Buffer identity is not its printed name."""
    operand: str
    mode: str
    form: str
    buffer: Any = field(compare=False, repr=False)
    storage_ref: Optional[str] = None
    view_ref: Optional[str] = None
    offsets: Tuple[Any, ...] = field(default=(), compare=False)
    extents: Tuple[Any, ...] = field(default=(), compare=False)
    extent_paths: Tuple[Optional[Tuple[str, ...]], ...] = ()
    strides: Tuple[Any, ...] = field(default=(), compare=False)
    element_offset: Any = field(default=None, compare=False)
    predicate: Any = field(default=None, compare=False)
    layout: str = 'compact'
    diagnostics: Tuple[str, ...] = ()
    access_mask: Any = field(default=None, compare=False)
    offset_locations: Tuple[OperandLocation, ...] = ()
    predicate_location: Optional[OperandLocation] = None
    effects: Tuple[AccessEffect, ...] = ()


@dataclass(frozen=True, eq=False)
class OperationSite:
    source: SourceRef
    occurrence: Tuple[int, ...]
    expression_path: Tuple[str, ...]
    use_id: Optional[str]
    kind: str
    name: str
    expression: Any = field(compare=False, repr=False)
    accesses: Tuple[AccessDescription, ...] = ()
    guards: Tuple[WorkGuard, ...] = ()
    reducer: Any = field(default=None, compare=False, repr=False)


@dataclass(frozen=True, eq=False)
class LocalWorkQuantity:
    """Occurrence-owned quantity; symbolic formula equality is not Python equality."""
    metric: str
    unit: str
    formula: Any = field(compare=False)
    availability: str
    basis: str
    buffer_ref: Optional[str] = None
    memory_scope: Optional[str] = None
    covered_dimensions: Tuple[str, ...] = ()


@dataclass(frozen=True)
class OperationFact:
    source: SourceRef
    occurrence: Tuple[int, ...]
    expression_path: Tuple[str, ...]
    context_ref: str
    issuer_ref: Optional[str]
    execution_status: str
    family: str
    name: str
    quantities: Tuple[LocalWorkQuantity, ...] = ()
    guards: Tuple[WorkGuard, ...] = ()
    diagnostics: Tuple[str, ...] = ()
    attributes: Tuple[Tuple[str, Any], ...] = field(default=(), compare=False)


@dataclass(frozen=True)
class OperationWorkResult:
    operations: Tuple[OperationFact, ...]
    queries: StructureQueryLog
    inherited_issues: Tuple[StructureIssue, ...] = ()


@dataclass(frozen=True)
class ScalarRecurrence:
    """One proved, unconditional private-scalar update per temporal iteration."""

    loop: SourceRef
    update: SourceRef
    buffer: Any = field(compare=False, repr=False)
    initial: Any = field(compare=False)
    delta: int


@dataclass(frozen=True)
class ElementStatement:
    """A deferred element store together with its definition-time context."""

    statement: Any = field(compare=False, repr=False)
    value: Any = field(compare=False, repr=False)
    lanes: Any = field(compare=False, repr=False)
    context: Any = field(compare=False, repr=False)
    source: SourceRef
    predicate: Any = field(default=None, compare=False, repr=False)
    guards: Tuple[Any, ...] = field(default=(), compare=False, repr=False)
    event_id: Optional[int] = field(default=None, compare=False)
    participation: Any = field(default=None, compare=False, repr=False)
    scope: Any = field(default=None, compare=False, repr=False)


@dataclass(frozen=True)
class ElementDefinition:
    """A lexical definition occurrence, retained before expression substitution."""

    statement: Any = field(compare=False, repr=False)
    context: Any = field(compare=False, repr=False)
    definition: Any = field(compare=False, repr=False)
    lanes: Tuple[Any, ...] = field(compare=False, repr=False)
    source: SourceRef
    participation: Any = field(compare=False, repr=False)
    scope: Any = field(compare=False, repr=False)
    event_id: Optional[int] = field(default=None, compare=False)


@dataclass(frozen=True)
class DefinitionUse:
    """An original variable use; parent links are not arithmetic consumers."""

    variable: Any = field(compare=False, repr=False)
    source: SourceRef
    role: str
    parent: Any = field(default=None, compare=False, repr=False)


@dataclass(frozen=True)
class DefinitionOperand:
    """A proved definition's value operand, not a replacement address fact."""

    variable: Any = field(compare=False, repr=False)
    definition: Any = field(compare=False, repr=False)
    symbol: Any = field(compare=False, repr=False)


@dataclass(frozen=True)
class MaterializedValue:
    """A projected symbol is either a produced tile or an inline scalar fact."""

    buffer: Any = field(default=None, compare=False, repr=False)
    access: Any = field(default=None, compare=False, repr=False)
    scalar: Any = field(default=None, compare=False, repr=False)


@dataclass(frozen=True)
class ProducedDefinition:
    """One captured value and its real source-product owners."""

    record: Any = field(compare=False, repr=False)
    operand: DefinitionOperand = field(compare=False, repr=False)
    value: MaterializedValue = field(compare=False, repr=False)
    products: Tuple[Any, ...] = field(default=(), compare=False, repr=False)


@dataclass(frozen=True)
class DefinitionValueUse:
    """A direct witness use, checked against actual invocation products."""

    definition: Any = field(compare=False, repr=False)
    producer_event: int
    consumer_event: int
    product_keys: Tuple[Tuple[int, int], ...]
    value: Optional[str] = None


@dataclass(frozen=True)
class SourceBuffer:
    """Physical storage identity and declaration, independent of SSA values."""

    storage_id: str
    scope: str
    dtype: str
    shape: Tuple[int, ...]
    strides: Tuple[str, ...] = ()
    element_offset: str = "0"
    synthetic: bool = False
    data: Any = field(default=None, compare=False, repr=False)
    declaration: Any = field(default=None, compare=False, repr=False)


@dataclass(frozen=True)
class EvaluationDefinition:
    """Immutable provenance of a value definition, not another value resolver."""

    value: Any = field(compare=False, repr=False)
    ranges: Tuple[Any, ...] = field(compare=False, repr=False)
    parents: Tuple[Any, ...] = field(default=(), compare=False, repr=False)
    scope: Any = field(default=None, compare=False)


@dataclass(frozen=True)
class ExpressionOccurrence:
    """One evaluation occurrence before arithmetic CSE or load merging."""

    expression: Any = field(compare=False, repr=False)
    guards: Tuple[Any, ...] = field(default=(), compare=False, repr=False)


@dataclass
class DefinitionConsumption:
    """Ownership evidence; retains the immutable witness, not a value table."""

    definition: EvaluationDefinition
    element_consumers: int = 0
    external: bool = False
    guarded: bool = False


@dataclass(frozen=True)
class LaneIntervals:
    """Union of half-open intervals on one logical lane; axis -1 means full."""

    axis: int
    intervals: Tuple[Tuple[int, int], ...]


@dataclass(frozen=True)
class ParticipationDomain:
    """A symbolic execution domain, never a collection of per-thread graphs."""

    temporal: Tuple[str, ...] = ()
    work_coordinates: Tuple[Tuple[str, int], ...] = ()
    logical_lanes: Tuple[Tuple[str, int, str], ...] = ()
    physical_threads: Optional[Tuple[int, int]] = None
    thread_selection: Optional[Tuple[int, int, int]] = None
    predicates: Tuple[str, ...] = ()
    lane_bindings: Tuple[Any, ...] = field(default=(), compare=False, repr=False)
    coordinate_bindings: Tuple[Any, ...] = field(default=(), compare=False, repr=False)
    predicate_expressions: Tuple[Any, ...] = field(default=(), compare=False, repr=False)
    guard_facts: Tuple[Any, ...] = field(default=(), compare=False, repr=False)
    physical_binding: Any = field(default=None, compare=False, repr=False)
    # (source axis, normalized lane, source start, lane count), recorded at normalization.
    lane_coordinates: Tuple[Any, ...] = field(default=(), compare=False, repr=False)


@dataclass(frozen=True)
class AccessFact:
    """One generated operation's access, not every access of its source statement."""

    storage: SourceBuffer
    value: str
    mode: str
    indices: Tuple[str, ...]
    normalized_indices: Tuple[str, ...]
    extents: Tuple[int, ...]
    participation: ParticipationDomain
    coverage: str
    proof: str
    executed_elements: int
    footprint_elements: Optional[int]
    sources: Tuple[SourceRef, ...] = field(default=(), compare=False)
    predicate: Optional[str] = None
    index_expressions: Tuple[Any, ...] = field(default=(), compare=False, repr=False)
    normalized_expressions: Tuple[Any, ...] = field(default=(), compare=False, repr=False)
    predicate_expressions: Tuple[Any, ...] = field(default=(), compare=False, repr=False)
    initialization_excluded: Optional[InitialWrite] = None
    projection: Optional["ValueProjection"] = None
    participant_semantics: str = 'unspecified'  # collective_tile | thread_indexed


@dataclass(frozen=True)
class TileRegion:
    """Exact Cartesian image or an unexpanded indexed access, never a version.

    Bounds are half-open. None means indexed/unresolved, not an empty region.
    Original guards, lane maps and view identity remain in access. Byte bounds
    are constructed only for an explicitly requested physical-view comparison.
    """

    access: AccessFact
    space: str
    bounds: Optional[Tuple[Tuple[Any, Any], ...]] = field(default=None, compare=False)
    reason: str = ""
    empty: bool = False           # empty execution, including scalar/rank-zero images


@dataclass(frozen=True)
class RegionRelation:
    """Geometry in a common coordinate context; no order or write-kill verdict."""

    kind: str
    intersection: Optional[TileRegion] = None
    reason: str = ""
    used_bytes: bool = False


@dataclass(frozen=True)
class InterpretationGap:
    """Localized missing interpretation; identity is an occurrence, not a name.

    Producers use event/effect/operand or boundary identity for gap_id. This is
    neither a kernel-validity verdict nor permission to model absent edges.
    """

    gap_id: str
    category: str
    rule: str
    reason: str
    sources: Tuple[SourceRef, ...]
    scope: Tuple[SourceRef, ...] = ()
    operations: Tuple[str, ...] = ()
    affected_outputs: Tuple[str, ...] = ("synchronization", "latency", "timeline")

    def __post_init__(self) -> None:
        if not all(isinstance(value, str) and value.strip() for value in
                   (self.gap_id, self.category, self.rule, self.reason)):
            raise ValueError("interpretation gap requires identity, category, rule and reason")
        if not self.affected_outputs or any(not isinstance(x, str) or not x for x in self.affected_outputs):
            raise ValueError("interpretation gap requires affected outputs")


@dataclass(frozen=True)
class IterationSelection:
    axis: ExecutionAxis
    interval: Tuple[int, int]       # half-open source coordinates, not ordinals


@dataclass(frozen=True)
class AxisRelation:
    source_axis: ExecutionAxis
    target_axis: ExecutionAxis
    coordinate_delta: int          # target coordinate minus source coordinate
    target_interval: Tuple[int, int]


@dataclass(frozen=True)
class AccessOccurrence:
    source: SourceRef
    product: int
    operand: int
    region: TileRegion = field(compare=False)
    iterations: Tuple[IterationSelection, ...] = ()
    owner_id: Optional[int] = None
    participants: Optional["ParticipantBox"] = None
    domain: Optional[EffectiveDomain] = field(default=None, compare=False)
    product_key: Optional[Tuple[int, int]] = None

    @property
    def operation_key(self):
        return self.product_key if self.product_key is not None else (self.source, self.product)


@dataclass(frozen=True)
class RegionFrontier:
    occurrence: AccessOccurrence
    region: TileRegion = field(compare=False)


@dataclass(frozen=True)
class AllocationFrontier:
    storage: SourceBuffer = field(compare=False)
    writers: Tuple[RegionFrontier, ...] = ()
    readers: Tuple[RegionFrontier, ...] = ()
    unresolved: Tuple[AccessOccurrence, ...] = ()


@dataclass(frozen=True)
class SequenceState:
    allocations: Tuple[AllocationFrontier, ...] = ()
    unknown_effects: bool = False


@dataclass(frozen=True)
class DataDependency:
    """Endpoint families are independent unless an axis equation connects them."""
    source: AccessOccurrence
    target: AccessOccurrence
    kind: str                       # RAW, WAR, WAW; tile-value constraints
    intersection: TileRegion = field(compare=False)
    source_event: str = 'done'
    target_event: str = 'start'
    axis_relations: Tuple[AxisRelation, ...] = ()


@dataclass(frozen=True)
class SequenceTransfer:
    """Subtree boundary summary, built without a concrete incoming state.

    Applying a summary uses the same composition operator. With a bare caller
    state, first writes belong only to this subtree. With a full caller summary,
    the result describes the composed scope, including the caller's first writes,
    entry demands, dependencies and diagnostics.
    When incomplete, frontiers and edges describe interpreted subfragments only,
    not a definite whole-scope version graph. Keep gaps and unresolved effects
    attached; consumers must not project these fields as a complete analysis.
    Composition specializes existing boundary geometry to its common subdomain,
    preserving cut fragments and historical gaps. Children are diagnostic body
    snapshots, not additional live frontiers. Loop closure records the selected
    body it consumed; nested child snapshots are not rewritten by specialization.
    """

    state: SequenceState
    dependencies: Tuple[DataDependency, ...] = ()
    entry_reads: Tuple[RegionFrontier, ...] = ()
    unresolved_reads: Tuple[AccessOccurrence, ...] = ()
    gaps: Tuple[InterpretationGap, ...] = ()
    first_writes: Tuple[RegionFrontier, ...] = ()
    children: Tuple[Tuple[SourceRef, "SequenceTransfer"], ...] = ()

    @property
    def complete(self):
        return not (self.gaps or self.state.unknown_effects or
                    any(a.unresolved for a in self.state.allocations))


@dataclass(frozen=True)
class TransferCase:
    domain: EffectiveDomain = field(compare=False)
    transfer: SequenceTransfer


@dataclass(frozen=True)
class ConditionalTransfer:
    """Complete alternatives are not a selected numerical execution."""

    domain: EffectiveDomain = field(compare=False)
    cases: Tuple[TransferCase, ...] = ()
    gaps: Tuple[InterpretationGap, ...] = ()

    @property
    def complete(self):
        return not self.gaps and all(
            c.transfer.complete and not c.domain.gaps for c in self.cases)


@dataclass(frozen=True)
class ParticipantBox:
    """State partition at source boundaries, never a per-thread cost model."""
    axes: Tuple[ExecutionAxis, ...]
    intervals: Tuple[Tuple[int, int], ...]


@dataclass(frozen=True)
class OperationOwner:
    owner_id: int
    source: SourceRef
    product_index: int
    domain: EffectiveDomain = field(compare=False)
    product: Any = field(compare=False)
    measure: Optional[DomainMeasure] = field(default=None, compare=False)
    product_key: Optional[Tuple[int, int]] = None


@dataclass(frozen=True)
class ParticipantCell:
    participants: ParticipantBox
    summary: ConditionalTransfer
    owners: Tuple[int, ...] = ()
    physical_accesses: Tuple[AccessOccurrence, ...] = ()
    local_demands: Tuple[RegionFrontier, ...] = ()


@dataclass(frozen=True)
class ParticipantTransfer:
    root: RecursiveNode = field(compare=False)
    cells: Tuple[ParticipantCell, ...] = ()
    owners: Tuple[OperationOwner, ...] = ()
    deferred: Tuple[Tuple[SourceRef, str], ...] = ()
    gaps: Tuple[InterpretationGap, ...] = ()

    @property
    def local_complete(self):
        """Local data/temporal extraction only, not synchronization completion."""
        return not self.gaps and all(c.summary.complete for c in self.cells)

    @property
    def complete(self):
        return (self.local_complete and not self.deferred and
                not any(c.physical_accesses or c.local_demands for c in self.cells))



@dataclass(frozen=True)
class SyncIdentity:
    """Local inventory identity; names never identify a memory barrier."""
    token: int
    scope: SourceRef
    kind: str
    allocation: Any = field(default=None, compare=False, repr=False)
    named_id: Optional[int] = None


@dataclass(frozen=True)
class SyncDeclaration:
    identity: SyncIdentity
    domain: EffectiveDomain = field(compare=False)
    buffer: Any = field(default=None, compare=False, repr=False)
    counts: Tuple[Any, ...] = field(default=(), compare=False)
    initial_phase: Optional[int] = None
    original_counts: Tuple[Any, ...] = field(default=(), compare=False, repr=False)


@dataclass(frozen=True)
class SyncEffect:
    """Typed fact, not a matched cohort or proof of operation completion."""
    source: SourceRef
    effect_index: int
    call: str
    kind: str
    domain: EffectiveDomain = field(compare=False)
    mechanism: str = ""
    identity: Optional[SyncIdentity] = None
    slot: Any = field(default=None, compare=False)
    parity: Any = field(default=None, compare=False)
    expected_count: Any = field(default=None, compare=False)
    transaction_bytes: Any = field(default=None, compare=False)
    group_limit: Any = field(default=None, compare=False)
    contribution: str = "none"
    leader_scope: Any = field(default=None, compare=False)
    owner_ids: Tuple[int, ...] = ()
    operands: Tuple[Any, ...] = field(default=(), compare=False, repr=False)
    annotations: Tuple[Tuple[str, Any], ...] = field(default=(), compare=False, repr=False)
    payload_regions: Tuple[Any, ...] = field(default=(), compare=False, repr=False)
    payload_rule: str = ""
    origin: str = "explicit"


@dataclass(frozen=True)
class SyncInventory:
    root: RecursiveNode = field(compare=False)
    declarations: Tuple[SyncDeclaration, ...] = ()
    effects: Tuple[SyncEffect, ...] = ()
    gaps: Tuple[InterpretationGap, ...] = ()

    @property
    def decoded(self):
        """Only the synchronization inventory; no closure/latency claim."""
        return not self.gaps

@dataclass(frozen=True)
class SyncContribution:
    """One occurrence's issuer count, not an arrival-cohort sum."""
    effect: SyncEffect = field(compare=False)
    count: Optional[int] = None
    gaps: Tuple[str, ...] = ()


@dataclass(frozen=True)
class SyncIssuerSupport:
    """Original election support, not a cell-local election or completion set."""
    effect: SyncEffect = field(compare=False)
    count: Optional[int] = None
    warp_axis: Optional[ExecutionAxis] = field(default=None, compare=False)
    warp_period: Optional[int] = None
    gaps: Tuple[str, ...] = ()


@dataclass(frozen=True)
class TransactionAmount:
    """Bytes per source occurrence, not per loop or a generation closure."""
    expression: Any = field(default=None, compare=False)
    per_issuer_bytes: Any = field(default=None, compare=False)
    issuer_count: Optional[int] = None
    aggregate_bytes: Any = field(default=None, compare=False)
    gaps: Tuple[str, ...] = ()


@dataclass(frozen=True)
class CopyTransaction:
    """One original copy with distinct implicit expect/completion endpoints."""
    effect: SyncEffect = field(compare=False)
    owner: Optional[OperationOwner] = field(default=None, compare=False)
    expectation: Optional[SyncEffect] = field(default=None, compare=False)
    completion: Optional[SyncEffect] = field(default=None, compare=False)
    amount: TransactionAmount = field(default_factory=TransactionAmount)
    gaps: Tuple[str, ...] = ()


@dataclass(frozen=True)
class ExplicitTransactionExpectation:
    effect: SyncEffect = field(compare=False)
    amount: TransactionAmount = field(default_factory=TransactionAmount)


@dataclass(frozen=True)
class TransactionFacts:
    inventory: SyncInventory = field(compare=False)
    participants: ParticipantTransfer = field(compare=False)
    copies: Tuple[CopyTransaction, ...] = ()
    expectations: Tuple[ExplicitTransactionExpectation, ...] = ()
    gaps: Tuple[InterpretationGap, ...] = ()


@dataclass(frozen=True)
class SlotVisit:
    """Exact residue-class visits in original temporal coordinates."""
    axis: ExecutionAxis
    domain: EffectiveDomain = field(compare=False)
    slot: int
    begin: int
    end: int
    residue: int = 0
    period: int = 1
    empty: bool = False


@dataclass(frozen=True)
class SlotVisits:
    expression: Any = field(compare=False, repr=False)
    axis: ExecutionAxis
    domain: EffectiveDomain = field(compare=False)
    visits: Tuple[SlotVisit, ...] = ()
    gaps: Tuple[str, ...] = ()

@dataclass(frozen=True)
class OccurrenceTerm:
    """One source occurrence domain, optionally restricted to residue visits."""
    domain: EffectiveDomain = field(compare=False)
    visit: Optional[SlotVisit] = field(default=None, compare=False)


@dataclass(frozen=True)
class OrdinalImage:
    """Arithmetic inverse only; no queue/barrier ownership or completion claim.

    Retain the original domain alongside image. Parameter/epoch conditions in
    that domain are not replaced by the inclusive ordinal bounds.
    """
    domain: EffectiveDomain = field(compare=False)
    ordinal: Any = field(compare=False)
    coordinates: Tuple[Tuple[ExecutionAxis, Any], ...] = field(default=(), compare=False)
    image: Any = field(default=None, compare=False)
    bounds: Optional[Tuple[int, int]] = None
    gaps: Tuple[str, ...] = ()


@dataclass(frozen=True)
class AsyncQueueIdentity:
    """One launch/participant/mechanism queue, not a separate work owner."""
    scope: SourceRef
    participants: ParticipantBox
    mechanism: str


@dataclass(frozen=True)
class QueueChannel:
    """Commit channel or one source wait's fixed-limit occurrence channel."""
    kind: str
    source: Optional[SourceRef] = None
    effect_index: int = -1
    wait_limit: Optional[int] = None


@dataclass(frozen=True)
class QueueCursor:
    channel: QueueChannel
    value: Any = field(compare=False)
    upper_bound: int = 0


@dataclass(frozen=True)
class QueueEndpoint:
    """An original event/boundary and its before-cursors, not completion."""
    source: SourceRef
    domain: EffectiveDomain = field(compare=False)
    boundary: str
    effect: Optional[SyncEffect] = field(default=None, compare=False)
    owner_ids: Tuple[int, ...] = ()
    advances: Optional[QueueChannel] = None
    wait_limit: Optional[int] = None
    cursors: Tuple[QueueCursor, ...] = field(default=(), compare=False)
    gaps: Tuple[str, ...] = ()

    @property
    def visit(self):
        # The queue slice has no per-slot selector: each commit is one group.
        return None


@dataclass(frozen=True)
class QueueStreamSummary:
    identity: AsyncQueueIdentity
    endpoints: Tuple[QueueEndpoint, ...] = ()
    totals: Tuple[QueueCursor, ...] = ()
    gaps: Tuple[InterpretationGap, ...] = ()


@dataclass(frozen=True)
class QueueStreams:
    inventory: SyncInventory = field(compare=False)
    participants: ParticipantTransfer = field(compare=False)
    summaries: Tuple[QueueStreamSummary, ...] = ()
    gaps: Tuple[InterpretationGap, ...] = ()


@dataclass(frozen=True)
class QueueCompletionWitness:
    """A preceding wait occurrence in the receiving endpoint's coordinates."""
    observer: QueueEndpoint = field(compare=False)
    ordinal: Any = field(compare=False)
    coordinates: Tuple[Tuple[ExecutionAxis, Any], ...] = field(compare=False)
    condition: Any = field(compare=False)
    completed_prefix: Any = field(compare=False)


@dataclass(frozen=True)
class QueueCompletionCut:
    """First-guarantee interval [before, after) only when gaps is empty.

    Values are in the original wait's coordinates. With gaps, before/after are
    only established lower bounds; never reattribute first completion from them.
    """
    queue: AsyncQueueIdentity
    wait: QueueEndpoint = field(compare=False)
    committed: Any = field(compare=False)
    before: Any = field(compare=False)
    after: Any = field(compare=False)
    witnesses: Tuple[QueueCompletionWitness, ...] = ()
    gaps: Tuple[str, ...] = ()


@dataclass(frozen=True)
class QueueGroupCompletion:
    """A source group and its earliest established wait, not a whole-owner join.

    source_coordinates map original commit axes into the target wait coordinates
    (and possibly the symbolic group coordinate). condition retains exact image,
    iteration domain and the newly guaranteed interval.
    """
    cut: QueueCompletionCut = field(compare=False)
    commit: QueueEndpoint = field(compare=False)
    group: Any = field(compare=False)
    source_coordinates: Tuple[Tuple[ExecutionAxis, Any], ...] = field(compare=False)
    condition: Any = field(compare=False)


@dataclass(frozen=True)
class QueueCompletions:
    streams: QueueStreams = field(compare=False)
    cuts: Tuple[QueueCompletionCut, ...] = ()
    relations: Tuple[QueueGroupCompletion, ...] = ()
    gaps: Tuple[InterpretationGap, ...] = ()


@dataclass(frozen=True)
class QueueObserverAlternative:
    """A guarded edge instance AND the occurrence of its wait-return endpoint.

    Wait/group coordinates are local binders, independent for each alternative.
    condition alone denotes applicability, never that the wait has completed.
    """
    relation: QueueGroupCompletion = field(compare=False)
    completion: QueueEndpoint = field(compare=False)
    wait_coordinates: Tuple[Tuple[ExecutionAxis, Any], ...] = field(compare=False)
    group_parameter: Any = field(compare=False)
    group_upper_bound: int
    condition: Any = field(compare=False)


@dataclass(frozen=True)
class QueueCellRequirement:
    """One required physical cell, with OR alternatives for completion."""
    participants: ParticipantBox
    commits: Tuple[QueueEndpoint, ...] = field(default=(), compare=False)
    observers: Tuple[QueueObserverAlternative, ...] = field(default=(), compare=False)
    gaps: Tuple[str, ...] = ()


@dataclass(frozen=True)
class QueueOwnerRequirement:
    """AND all required cells for one original dynamic owner invocation.

    This is a completion requirement, not a certificate that every invocation
    eventually completes. Local observer coordinates are existentially bound
    by their edge domains; no quantified search is performed here.
    With partition_gaps, cells are retained partial records, NOT a complete
    owner AND condition. Local observer gaps do not invalidate known alternatives.
    """
    owner: OperationOwner = field(compare=False)
    participants: ParticipantBox
    coordinates: Tuple[Tuple[ExecutionAxis, Any], ...] = field(compare=False)
    cells: Tuple[QueueCellRequirement, ...] = ()
    partition_gaps: Tuple[str, ...] = ()
    gaps: Tuple[InterpretationGap, ...] = ()


@dataclass(frozen=True)
class QueueOwnerRequirements:
    completions: QueueCompletions = field(compare=False)
    requirements: Tuple[QueueOwnerRequirement, ...] = ()
    gaps: Tuple[InterpretationGap, ...] = ()


@dataclass(frozen=True)
class QueueInterpretation:
    """Recursive queue result and exact original product-to-event identities."""
    requirements: QueueOwnerRequirements = field(compare=False)
    bindings: Tuple[Tuple[int, int, int], ...] = ()  # owner, event, product
    gaps: Tuple[str, ...] = ()


@dataclass(frozen=True)
class QueueOccurrenceMapping:
    """Source occurrence to an actual canonical loop operation, not new work."""
    key: Tuple[int, int]
    target_path: Tuple[Any, ...]
    target_loop: Tuple[Any, ...]
    kind: str
    source_axis: Any = field(compare=False)
    source_interval: Optional[Tuple[int, int]]
    iteration: Any = field(compare=False)
    offset: int
    target_interval: Tuple[int, int]
    provenance: str = "identity_retained"


@dataclass(frozen=True)
class QueueBoundaryWitness:
    launch: str
    scope: tuple
    source: str
    target: str
    distance: int
    interval: Tuple[int, int]
    source_key: Tuple[int, int]
    target_key: Tuple[int, int]
    waits: Tuple[SourceRef, ...]
    provenance: str
    kind: str = "source_fixed"
    frontier: Optional[str] = None


@dataclass(frozen=True)
class QueueProjection:
    status: str
    sources: Tuple[SourceRef, ...]
    reason: str = ""
    relations: Tuple["TypedRelation", ...] = ()
    mappings: Tuple[QueueOccurrenceMapping, ...] = ()
    fixed_coverage: Tuple[QueueBoundaryWitness, ...] = ()
    template_extensions: Tuple[QueueBoundaryWitness, ...] = ()


@dataclass(frozen=True)
class SyncEventFamily:
    """A cell-qualified reference to an original effect, not additional work."""
    effect: SyncEffect = field(compare=False)
    participants: ParticipantBox
    domain: EffectiveDomain = field(compare=False)
    slot: int
    channel: str
    advances: bool
    visit: Optional[SlotVisit] = field(default=None, compare=False)
    rank: Any = field(default=0, compare=False)
    rank_bound: int = 0
    epoch_axes: Tuple[ExecutionAxis, ...] = field(default=(), compare=False)
    cursors: Tuple["SyncChannelCount", ...] = field(default=(), compare=False)


@dataclass(frozen=True)
class SyncChannelCount:
    identity: SyncIdentity
    slot: int
    channel: str
    value: Any = field(compare=False)
    upper_bound: int = 0
    epoch_axes: Tuple[ExecutionAxis, ...] = field(default=(), compare=False)


@dataclass(frozen=True)
class SyncStreamSummary:
    participants: ParticipantBox
    families: Tuple[SyncEventFamily, ...] = ()
    totals: Tuple[SyncChannelCount, ...] = ()
    gaps: Tuple[InterpretationGap, ...] = ()


@dataclass(frozen=True)
class SyncStreams:
    inventory: SyncInventory = field(compare=False)
    participants: ParticipantTransfer = field(compare=False)
    summaries: Tuple[SyncStreamSummary, ...] = ()
    gaps: Tuple[InterpretationGap, ...] = ()

    @property
    def complete(self):
        """Exact stream ordinals only; not cohort or completion closure."""
        return (self.inventory.decoded and not self.gaps and
                all(not s.gaps for s in self.summaries))


@dataclass(frozen=True)
class SyncOrdinalMap:
    """Partial source-occurrence inverse, not a hardware generation assignment.

    Coordinates are valid only under image AND the original family's domain.
    Epoch/coherent coordinates remain parameters in that original domain.
    """
    family: SyncEventFamily = field(compare=False)
    channel: str
    ordinal: Any = field(compare=False)
    coordinates: Tuple[Tuple[ExecutionAxis, Any], ...] = field(default=(), compare=False)
    image: Any = field(default=None, compare=False)
    bounds: Optional[Tuple[int, int]] = None  # inclusive ordinal endpoints
    gaps: Tuple[str, ...] = ()


@dataclass(frozen=True)
class CohortContribution:
    participants: ParticipantBox
    weight: int
    total: Any = field(compare=False)
    families: Tuple[SyncEventFamily, ...] = field(compare=False)


@dataclass(frozen=True)
class BarrierCohortCandidate:
    """Count-aligned candidates, NOT established hardware generations."""
    identity: SyncIdentity
    slot: int
    epoch_axes: Tuple[ExecutionAxis, ...] = field(compare=False)
    ordinal: Any = field(compare=False)
    target: int
    contributions: Tuple[CohortContribution, ...] = field(compare=False)
    count: Any = field(compare=False)
    support: Any = field(compare=False)
    aligned: Any = field(compare=False)
    count_satisfied: Any = field(compare=False)
    pending: Any = field(compare=False)
    unassociated: Any = field(compare=False)
    generation_established: bool = False
    ordinal_gaps: Tuple[InterpretationGap, ...] = ()


@dataclass(frozen=True)
class CohortAttachment:
    """One original effect, potentially referenced by several physical cells."""
    cohort: BarrierCohortCandidate = field(compare=False)
    families: Tuple[SyncEventFamily, ...] = field(compare=False)
    relation: Any = field(compare=False)
    kind: str


@dataclass(frozen=True)
class SyncCohortCandidates:
    streams: SyncStreams = field(compare=False)
    cohorts: Tuple[BarrierCohortCandidate, ...] = field(default=(), compare=False)
    attachments: Tuple[CohortAttachment, ...] = field(default=(), compare=False)
    unassociated: Tuple[SyncEventFamily, ...] = field(default=(), compare=False)
    gaps: Tuple[InterpretationGap, ...] = ()

@dataclass(frozen=True)
class SyncGenerationAssignment:
    """Original endpoint and symbolic generation; memory -1 is an initial token."""
    family: SyncEventFamily = field(compare=False)
    cohort: BarrierCohortCandidate = field(compare=False)
    generation: Any = field(compare=False)
    basis: str = 'reciprocal'


@dataclass(frozen=True)
class MemoryProgressionCertificate:
    """Internal association only; external protocols and transactions stay open."""
    cohorts: Tuple[BarrierCohortCandidate, ...] = field(compare=False)
    assignments: Tuple[SyncGenerationAssignment, ...] = field(compare=False)
    external_waits: Tuple[SyncEventFamily, ...] = field(default=(), compare=False)
    kind: str = 'reciprocal'


@dataclass(frozen=True)
class MemoryGenerations:
    candidates: SyncCohortCandidates = field(compare=False)
    certificates: Tuple[MemoryProgressionCertificate, ...] = field(default=(), compare=False)
    assignments: Tuple[SyncGenerationAssignment, ...] = field(default=(), compare=False)
    unassociated: Tuple[SyncEventFamily, ...] = field(default=(), compare=False)
    gaps: Tuple[InterpretationGap, ...] = ()


@dataclass(frozen=True)
class TransactionBoundaryOccurrence:
    """Advancing endpoint projected into a transaction's original coordinates."""
    family: SyncEventFamily = field(compare=False)
    coordinates: Tuple[Tuple[ExecutionAxis, Any], ...] = field(compare=False)
    condition: Any = field(compare=False)


@dataclass(frozen=True)
class TransactionGenerationCase:
    generation: Any = field(compare=False)
    condition: Any = field(compare=False)
    basis: str
    upper: TransactionBoundaryOccurrence
    lower: Tuple[TransactionBoundaryOccurrence, ...] = ()


@dataclass(frozen=True)
class TransactionGenerationReference:
    """Per-cell association only, not whole-copy coverage or completion."""
    transaction: Any = field(compare=False)
    family: Optional[SyncEventFamily] = field(default=None, compare=False)
    cohort: Optional[BarrierCohortCandidate] = field(default=None, compare=False)
    cases: Tuple[TransactionGenerationCase, ...] = ()
    residual: Any = field(default=None, compare=False)  # None: full uninterpreted domain
    gaps: Tuple[str, ...] = ()


@dataclass(frozen=True)
class TransactionGenerations:
    facts: TransactionFacts = field(compare=False)
    memory: MemoryGenerations = field(compare=False)
    references: Tuple[TransactionGenerationReference, ...] = ()
    gaps: Tuple[InterpretationGap, ...] = ()


@dataclass(frozen=True)
class TransactionIssuerCell:
    participants: ParticipantBox
    references: Tuple[TransactionGenerationReference, ...] = ()


@dataclass(frozen=True)
class TransactionSourceCase:
    cohort: BarrierCohortCandidate = field(compare=False)
    generation: Any = field(compare=False)
    condition: Any = field(compare=False)


@dataclass(frozen=True)
class TransactionSourceAssociation:
    transaction: Any = field(compare=False)
    support: SyncIssuerSupport
    references: Tuple[TransactionGenerationReference, ...] = ()
    cells: Tuple[TransactionIssuerCell, ...] = ()
    cases: Tuple[TransactionSourceCase, ...] = ()
    residual: Any = field(default=None, compare=False)
    gaps: Tuple[str, ...] = ()


@dataclass(frozen=True)
class TransactionByteObligation:
    """One row per original source/kind; not observed completion or new work."""
    association: TransactionSourceAssociation
    kind: str
    endpoint: Optional[SyncEffect] = field(compare=False)
    amount: TransactionAmount


@dataclass(frozen=True)
class TransactionObligations:
    generations: TransactionGenerations = field(compare=False)
    associations: Tuple[TransactionSourceAssociation, ...] = ()
    obligations: Tuple[TransactionByteObligation, ...] = ()
    gaps: Tuple[InterpretationGap, ...] = ()


@dataclass(frozen=True)
class NamedReleasePrecondition:
    """A source release before an arrival, in the target ordinal coordinate.

    These are candidate generation relations, not established hardware release
    or scheduling edges. Applicability is never trimmed by count support.
    """
    source: SyncEventFamily = field(compare=False)
    target: SyncEventFamily = field(compare=False)
    source_cohort: BarrierCohortCandidate = field(compare=False)
    target_cohort: BarrierCohortCandidate = field(compare=False)
    ordinal: Any = field(compare=False)
    source_generation: Any = field(compare=False)
    domain: Any = field(compare=False)
    count_supported: Any = field(compare=False)
    distance: Optional[int] = None


@dataclass(frozen=True)
class NamedBlockingEndpoint:
    """The original blocking endpoint, including any unsupported release tail."""
    family: SyncEventFamily = field(compare=False)
    cohort: BarrierCohortCandidate = field(compare=False)
    ordinal: Any = field(compare=False)
    domain: Any = field(compare=False)
    count_supported: Any = field(compare=False)


@dataclass(frozen=True)
class NamedSourceRelations:
    """Source order only; candidates retain the complete inventory for D3."""
    candidates: SyncCohortCandidates = field(compare=False)
    relations: Tuple[NamedReleasePrecondition, ...] = field(default=(), compare=False)
    blocking: Tuple[NamedBlockingEndpoint, ...] = field(default=(), compare=False)
    unresolved: Tuple[SyncEventFamily, ...] = field(default=(), compare=False)
    gaps: Tuple[InterpretationGap, ...] = ()


@dataclass(frozen=True)
class NamedNoOvertakeWitness:
    """Guarded source path from the preceding completion to this arrival."""
    family: SyncEventFamily = field(compare=False)
    cohort: BarrierCohortCandidate = field(compare=False)
    ordinal: Any = field(compare=False)
    domain: Any = field(compare=False)
    condition: Any = field(compare=False)


@dataclass(frozen=True)
class NamedProgressionCertificate:
    """Closed named-control association, relative to external prerequisites."""
    cohorts: Tuple[BarrierCohortCandidate, ...] = field(compare=False)
    assignments: Tuple[SyncGenerationAssignment, ...] = field(compare=False)
    relations: Tuple[NamedReleasePrecondition, ...] = field(compare=False)
    witnesses: Tuple[NamedNoOvertakeWitness, ...] = field(compare=False)


@dataclass(frozen=True)
class NamedGenerations:
    sources: NamedSourceRelations = field(compare=False)
    certificates: Tuple[NamedProgressionCertificate, ...] = field(default=(), compare=False)
    assignments: Tuple[SyncGenerationAssignment, ...] = field(default=(), compare=False)
    unassociated: Tuple[SyncEventFamily, ...] = field(default=(), compare=False)
    gaps: Tuple[InterpretationGap, ...] = ()


@dataclass(frozen=True)
class TemporalRegionMatch:
    """Coordinate equations only; neither delta establishes execution order.

    Intervals are effective variable coordinates, not zero-based loop ordinals.
    Invariant intervals describe all possible pairs, not a unique round map.
    """

    kind: str                      # exact, invariant, empty, disjoint, unresolved
    source_axis: ExecutionAxis
    target_axis: ExecutionAxis
    coordinate_delta: Optional[int] = None  # target variable minus source variable
    ordinal_delta: Optional[int] = None    # normalized by original axis origins
    source_interval: Optional[Tuple[int, int]] = None
    target_interval: Optional[Tuple[int, int]] = None
    reason: str = ''


@dataclass(frozen=True)
class ValueProjection:
    """A proved global load's mapping into a distinct synthetic logical value.

    This is provenance for target projection, not proof of target support.
    The physical source remains the producer's actual global read.
    """

    producer_op: str
    source_access: AccessFact
    source_slice: Tuple[Any, ...]
    logical_shape: Tuple[int, ...]
    proof: str = "proved_global_tile_projection"


@dataclass(frozen=True)
class EffectRecord:
    """An observed nonlocal effect; recognition does not prove model coverage."""

    call: str
    category: str
    arguments: Tuple[str, ...]
    source: Optional[SourceRef]
    loops: Tuple[str, ...] = ()
    threads: Optional[Tuple[int, int]] = None
    predicate: Optional[str] = None
    treatment: str = "recorded_unproven"
    logical_lanes: Tuple[Tuple[str, int, str], ...] = ()
    thread_selection: Optional[Tuple[int, int, int]] = None
    loop_sources: Tuple[SourceRef, ...] = ()
    resolved_arguments: Tuple[str, ...] = ()
    operands: Tuple[Any, ...] = field(default=(), compare=False, repr=False)
    occurrence: str = field(default="expression", compare=False)


@dataclass(frozen=True)
class CallFacts:
    """Definition-time tile-call operands and options, before target reduction."""

    name: str
    arguments: Tuple[str, ...]
    operands: Tuple[Any, ...] = field(compare=False, repr=False)
    annotations: Tuple[Tuple[str, Any], ...] = field(default=(), compare=False, repr=False)
    participation: Optional[ParticipationDomain] = field(default=None, compare=False)
    owning_loops: Tuple["SourceLoop", ...] = field(default=(), compare=False)


@dataclass(frozen=True)
class CompilerPipelineSchedule:
    """Uninterpreted compiler plan from the owning For and its actual children."""

    statements: Tuple[SourceRef, ...]
    annotations: Tuple[Tuple[str, Any], ...] = field(compare=False, repr=False)


@dataclass(frozen=True)
class SourceLoop:
    """Source invocation context; selected_slot executes once, not extent times."""

    source: SourceRef
    variable: Any = field(compare=False, repr=False)
    start: Any
    extent: Any
    execution: str = "temporal"
    selector: Any = field(default=None, compare=False, repr=False)
    pipeline_schedule: Optional[CompilerPipelineSchedule] = field(default=None, compare=False, repr=False)


@dataclass(frozen=True)
class SemanticSnapshot:
    """Detached adapter fields; immutable TIR handles retain source identity."""

    kind: str
    fields: Tuple[Tuple[str, Any], ...]


@dataclass(frozen=True)
class SourceEvent:
    """Visitor order; each effect is identified by (event_id, effect index).

    SourceRef is not unique among embedded effects. Root indices identify only
    the actual statement-level effect, never all effects of an Evaluate.
    """

    event_id: int
    source: SourceRef
    kind: str
    participation: ParticipationDomain
    owning_loops: Tuple[SourceLoop, ...]
    call: Optional[CallFacts] = None
    effects: Tuple[EffectRecord, ...] = ()
    products: Tuple[SemanticSnapshot, ...] = ()
    effect_order: str = "expression_occurrences_unordered"
    root_effect_indices: Tuple[int, ...] = ()


@dataclass(frozen=True)
class BarrierDeclaration:
    """Exact barrier_init annotation, not a proved synchronization protocol."""

    source: SourceRef
    data: Any = field(compare=False, repr=False)
    counts: Tuple[Any, ...]
    participation: ParticipationDomain
    owning_loops: Tuple[SourceLoop, ...] = ()
    storage_id: str = ""
    slots: Optional[int] = None
    resolved_counts: Tuple[Any, ...] = field(default=(), compare=False, repr=False)
    count_values: Tuple[Optional[int], ...] = ()
    count_reasons: Tuple[str, ...] = ()
    raw_annotation: Any = field(default=None, compare=False, repr=False)
    declaration_reason: str = ""
    status: str = "recorded_unproven"


@dataclass(frozen=True)
class RerollCandidate:
    """Before/after facts of the existing rewrite, never an equivalence proof."""

    actor: str
    before: Tuple[SemanticSnapshot, ...]
    after: Tuple[SemanticSnapshot, ...]
    retained: Tuple[Tuple[Tuple[Any, ...], Tuple[Any, ...]], ...]
    removed: Tuple[Tuple[Any, ...], ...]
    buffers: Tuple[Tuple[str, SemanticSnapshot], ...] = ()
    suppressed_markers: Tuple[SemanticSnapshot, ...] = ()
    status: str = "recorded_unproven"
    source_products: Tuple[Any, ...] = ()


@dataclass(frozen=True)
class SourceProductBinding:
    """Identity-preserved visitor product at a final neutral-program location."""

    event_id: int
    product_index: int
    canonical_path: Tuple[Any, ...]


@dataclass(frozen=True)
class InitialWrite:
    """This operation overwrites on the first iteration of this loop invocation."""

    loop: SourceRef
    predicate: str
    rule: str = "first_iteration_overwrite_then_accumulate"


def _tvm():
    # Keep TileLang optional until a symbolic trip count needs simplification.
    from tilelang import tvm
    return tvm


@dataclass
class Tensor:
    name: str
    shape: Tuple[int, ...]
    dtype: str
    squeeze: Tuple[int, ...] = ()   # source dims of extent 1 dropped from the declaration
    source: str = ""                # global buffer this declaration views
    view: Optional[Tuple[Any, ...]] = None  # ("box", per-dim specs) | ("flat",): a re-declaration of source bytes
    origin: Optional[SourceBuffer] = field(default=None, compare=False)


@dataclass
class Buf:
    name: str
    storage: str                    # smem | register
    shape: Tuple[int, ...]          # logical shape (stage dimension removed, unit dims dropped)
    dtype: str
    slots: Optional[int] = None     # ring depth
    carried: bool = False
    base: str = ""                  # source buffer (SSA versions and stage splits keep it)
    origin: Optional[SourceBuffer] = field(default=None, compare=False)


@dataclass
class Slice:
    tensor: str
    items: Tuple[Any, ...]          # ("tile", axis) | ("pick", (axes...)) | ("full",)


@dataclass
class Op:
    kind: str                       # load | store | move | gemm | elementwise | reduce
    name: str
    actor: Optional[str] = None
    src: Any = None                 # buffer name or Slice
    dst: Any = None
    engine: Optional[str] = None
    inputs: Tuple[str, ...] = ()
    output: Optional[str] = None
    ops: Tuple[Tuple[str, float, str], ...] = ()
    compute_dtype: str = "fp32"
    axis: int = 0
    reducer: str = "sum"
    accumulate: bool = False        # reads its own output (gemm without clear, reduce without clear)
    transpose_b: bool = False
    row_inputs: Tuple[str, ...] = ()  # inputs holding one value per output row
    mapped_inputs: Tuple[str, ...] = ()  # inputs read through an affine map (shape differs from the output)
    ring: Optional[Tuple[str, int]] = None  # ("read"|"write", slot offset c) of a ring access inside a loop
    window: int = 0
    barrier: Optional[Tuple[str, int]] = None  # ("arrive"|"sync", named barrier id) between roles
    sources: Tuple[SourceRef, ...] = field(default=(), compare=False)
    initialization: Optional[InitialWrite] = None
    call_facts: Optional[CallFacts] = field(default=None, compare=False)
    accesses: Tuple[AccessFact, ...] = ()


class CtaTrips:
    """A trip count that depends on the CTA index (causal or variable-length loops)."""

    def __init__(self, expr: Any) -> None:
        self.expr = expr

    def __add__(self, other: int) -> "CtaTrips":
        return CtaTrips(_tvm().arith.Analyzer().simplify(self.expr + other))

    def __eq__(self, other: Any) -> bool:
        return isinstance(other, CtaTrips) and str(self.expr) == str(other.expr)

    def __hash__(self) -> int:
        return hash(str(self.expr))

    def __str__(self) -> str:
        return str(self.expr)

    __repr__ = __str__


@dataclass
class LoopN:
    name: str
    trips: Any                      # int, or CtaTrips
    stages: Optional[int]
    body: List[Any] = field(default_factory=list)
    prologue: List[Any] = field(default_factory=list)
    epilogue: List[Any] = field(default_factory=list)
    issue_order: Dict[str, List[str]] = field(default_factory=dict)  # role -> op names in program order
    hints: List[Tuple[str, str, int]] = field(default_factory=list)  # (arrive op, gated op, distance)
    meta: Dict[str, Dict[str, Any]] = field(default_factory=dict)    # role -> loop start, barrier events before it
    sources: Tuple[SourceRef, ...] = field(default=(), compare=False)
    transformation_sources: Tuple[SourceRef, ...] = field(default=(), compare=False)
    state_dependencies: Tuple["StateDependency", ...] = ()


@dataclass(frozen=True, eq=False)
class LoopOccurrence:
    """Construction identity, not a name/provenance-based loop correspondence."""

    source: SourceLoop
    neutral: LoopN = field(repr=False)


@dataclass(frozen=True, eq=False)
class LoopEmission:
    """The neutral occurrence submitted to one public Builder loop call."""

    neutral: LoopN = field(repr=False)
    launch: str
    loop_id: str
    parents: Tuple[Tuple[str, str], ...] = ()


@dataclass(frozen=True)
class StateDependency:
    """An incoming/state read, not a claim that the target can express it."""

    scope: Tuple[SourceRef, ...]
    storage_id: str
    value: str
    reader: str
    writers: Tuple[str, ...]
    relation: str
    first_entry_required: bool
    iteration_distance: Optional[int]
    participation: ParticipationDomain
    status: str
    writer_participation: Tuple[ParticipationDomain, ...] = ()


@dataclass
class Program:
    grid: "OrderedDict[str, int]"
    threads: int
    tensors: Dict[str, Tensor]
    buffers: Dict[str, Buf]
    items: List[Any]
    actors: Tuple[str, ...]
    warp_specialized: bool
    notes: List[str] = field(default_factory=list)
    bindings: Tuple[Tuple[str, int], ...] = ()
    work_groups: Tuple[Tuple[str, Tuple[Tuple[str, int], ...]], ...] = ()   # group -> per-loop trips
    work_order: Tuple[Tuple[str, int], ...] = ()                           # runs of CTAs in launch order
    transformation_sources: Tuple[SourceRef, ...] = field(default=(), compare=False)
    effects: Tuple[EffectRecord, ...] = field(default=(), compare=False)
    call_sites: Tuple[Tuple[SourceRef, CallFacts], ...] = field(default=(), compare=False)
    source_events: Tuple[SourceEvent, ...] = field(default=(), compare=False)
    barrier_declarations: Tuple[BarrierDeclaration, ...] = field(default=(), compare=False)
    reroll_candidates: Tuple[RerollCandidate, ...] = field(default=(), compare=False)
    source_product_bindings: Tuple[SourceProductBinding, ...] = field(default=(), compare=False)
    queue_interpretation: Optional[QueueInterpretation] = field(default=None, compare=False, repr=False)
    ordinary_interpretation: Optional["OrdinaryInterpretation"] = field(default=None, compare=False, repr=False)
    loop_occurrences: Tuple[LoopOccurrence, ...] = field(default=(), compare=False, repr=False)
    pending_source_effects: Optional[Tuple[Tuple[int, int], ...]] = field(default=None, compare=False)
    cta_dispatch: Optional[CtaDispatch] = None
    source_limitations: Tuple[str, ...] = ()


@dataclass(frozen=True)
class MechanismChoice:
    engine: str
    basis: str
    assumption: bool = False


@dataclass(frozen=True)
class RelationEndpoint:
    """An actual emitted operation, not a generated-name convention."""

    operation: str
    event: str


@dataclass(frozen=True)
class TypedRelation:
    source: RelationEndpoint
    target: RelationEndpoint
    scope: Tuple[Tuple[str, str], ...]
    distance: int = 0
    lag_s: float = 0.0
    kind: str = "synchronization"
    rule: str = ""
    sources: Tuple[SourceRef, ...] = field(default=(), compare=False)
    launch: str = "main"
    name: str = ""


@dataclass(frozen=True, eq=False)
class BarrierHandoffContext:
    """One resolved coordinate/domain shared by all legs of a handoff.

    Identity matters: an equal-looking axis or condition is not a mapping.
    Applicability is retained, not proved or erased by contraction.
    """

    launch: str
    scope: Tuple[Tuple[str, str], ...]
    coordinate: Any
    applicability: Any


@dataclass(frozen=True)
class BarrierHandoffLeg:
    """Endpoint relative to a logical flip, in the context's coordinates.

    Incoming distance = flip iteration - predecessor iteration.
    Outgoing distance = successor iteration - flip iteration.
    """

    endpoint: RelationEndpoint
    distance: int
    context: BarrierHandoffContext = field(compare=False)
    sources: Tuple[SourceRef, ...] = ()


@dataclass(frozen=True, eq=False)
class BarrierHandoff:
    """Already-associated zero-work conjunction, not a barrier solver.

    Accounting/association remains upstream. A local gap means the incoming
    set is not complete. Initial satisfaction means a declaration-state seed,
    not a pre-loop arrival whose actual predecessors must still be preserved.
    """

    identity: SyncIdentity
    slot: Any
    epoch: Tuple[ExecutionAxis, ...]
    generation: Any
    context: BarrierHandoffContext
    incoming: Tuple[BarrierHandoffLeg, ...] = ()
    outgoing: Tuple[BarrierHandoffLeg, ...] = ()
    initially_satisfied: bool = False
    gaps: Tuple[str, ...] = ()


@dataclass(frozen=True, eq=False)
class BarrierHandoffRelations:
    """Candidates only; handoff context must be consumed before installation.

    In particular, a finite or conditional domain is NOT an unconditional
    periodic TypedRelation. No Program integration is implied by this record.
    """

    handoff: BarrierHandoff = field(compare=False)
    relations: Tuple[TypedRelation, ...] = ()
    gaps: Tuple[str, ...] = ()


@dataclass(frozen=True, eq=False)
class BarrierInterpretation:
    """One source ledger, sharing the queue's inventory and owner bindings."""

    queue: QueueInterpretation
    transactions: TransactionObligations

    @property
    def memory(self) -> MemoryGenerations:
        return self.transactions.generations.memory


@dataclass(frozen=True, eq=False)
class MemoryHandoffFamily:
    """View of one addressed symbolic cohort; cases are not extra executions.

    Arrival contributions and count expressions remain on cohort. Byte
    obligations remain on BarrierInterpretation.transactions, keyed by original
    association identity. Named cohorts are not memory families.
    """

    cohort: BarrierCohortCandidate
    waits: Tuple[SyncGenerationAssignment, ...]
    transaction_cases: Tuple[Tuple[TransactionSourceAssociation, TransactionSourceCase], ...]


@dataclass(frozen=True)
class BarrierArrivalWitness:
    event_id: int
    source_axis: Optional[SourceLoop]
    products: Tuple[Tuple[int, int], ...]
    waits: Tuple[int, ...]
    occurrences: Tuple[QueueOccurrenceMapping, ...] = ()
    source: Optional[SourceRef] = None
    participants: tuple = ()


@dataclass(frozen=True)
class BarrierFlipMigration:
    launch: str
    scope: tuple
    buffer: str
    operation: str
    actor: str
    replaced_dependencies: tuple = field(default=(), compare=False)
    sources: Tuple[SourceRef, ...] = ()


@dataclass(frozen=True)
class BarrierProjection:
    status: str
    relations: Tuple[TypedRelation, ...] = ()
    removed_slots: Tuple[Tuple[str, Tuple[Tuple[str, str], ...], str], ...] = ()
    gaps: Tuple[str, ...] = ()
    families: int = 0
    handoffs: Tuple[BarrierHandoffRelations, ...] = field(default=(), compare=False)
    flips: Tuple[BarrierFlipMigration, ...] = ()
    structural_coverage: Tuple["EffectCoverage", ...] = ()


@dataclass(frozen=True)
class EmittedSource:
    launch: str
    operation: str
    path: str
    scope: Tuple[Tuple[str, str], ...]
    adapter_operation: Optional[str]
    source_nodes: Tuple[str, ...]
    origin: str


@dataclass(frozen=True)
class EmittedProgram:
    """One official immutable Program and its adapter-owned evidence sidecar."""

    program: Any = field(compare=False, repr=False)
    sources: Tuple[EmittedSource, ...]
    relations: Tuple[TypedRelation, ...] = ()
    mechanisms: Tuple[Tuple[str, MechanismChoice], ...] = ()
    protocol: Optional["ProtocolResult"] = field(default=None, compare=False)
    ordinary: Optional["OrdinaryProjection"] = field(default=None, compare=False)
    loop_emissions: Tuple[LoopEmission, ...] = field(default=(), compare=False, repr=False)
    operand_bindings: Optional["TargetBindings"] = field(default=None, compare=False)
    source_limitations: Tuple[str, ...] = ()


@dataclass(frozen=True)
class TargetProductBinding:
    source_key: Tuple[int, int]
    canonical_path: tuple
    operation: Op = field(compare=False, repr=False)
    sites: tuple = field(compare=False, repr=False)


@dataclass(frozen=True)
class TargetOperandBinding:
    source_key: Tuple[int, int]
    operand_index: int
    canonical_path: tuple
    storage_id: str
    mode: str
    value: str
    representation_sites: tuple
    consumer: str
    reference: Any = field(compare=False, repr=False)


@dataclass(frozen=True)
class TargetBindings:
    """Retained-source attribution, not semantic admission or observed DAG edges."""
    products: Tuple[TargetProductBinding, ...] = ()
    operands: Tuple[TargetOperandBinding, ...] = ()
    gaps: Tuple[str, ...] = ()


@dataclass(frozen=True)
class AggregateProduct:
    key: Tuple[int, int]
    source: SourceRef
    consumed_axes: Tuple[ExecutionAxis, ...]
    original: Op = field(compare=False)


@dataclass(frozen=True)
class OrdinaryInterpretation:
    summary: ParticipantTransfer = field(compare=False)
    products: Tuple[AggregateProduct, ...] = ()
    gaps: Tuple[str, ...] = ()


@dataclass(frozen=True)
class OrdinaryConsumption:
    source_key: Tuple[int, int]
    target_key: Tuple[int, int]
    source_site: str
    target_site: str
    launch: str
    kind: str
    rule: str
    scope: tuple
    detail: tuple
    case: Tuple[int, int]
    relation_id: int
    source_iterations: tuple = ()
    target_iterations: tuple = ()
    equations: tuple = ()
    relation: Any = field(default=None, compare=False, repr=False)
    domain: Any = field(default=None, compare=False, repr=False)

    @property
    def source_position(self):
        return self.detail[0] if self.rule == "sequence_completion" else None

    @property
    def target_position(self):
        return self.detail[1] if self.rule == "sequence_completion" else None


@dataclass(frozen=True)
class OrdinaryProjection:
    consumed: Tuple[OrdinaryConsumption, ...] = ()
    gaps: Tuple[str, ...] = ()
    products: Tuple[AggregateProduct, ...] = ()
    empty: Tuple[OrdinaryConsumption, ...] = ()
    product_sites: Tuple[Tuple[Tuple[int, int], tuple], ...] = ()


@dataclass(frozen=True)
class EffectCoverage:
    event_id: int
    effect_index: int
    treatment: str
    rule: str
    relations: tuple = ()
    storage_ids: tuple = ()
    evidence: tuple = ()
    source_node: str = ""
    call: str = ""


@dataclass(frozen=True)
class ProtocolResult:
    relations: tuple = ()
    coverage: tuple = ()
    transformations: tuple = ()
    approximations: tuple = ()
    compiler_schedules: tuple = ()
    queue_projections: Tuple[QueueProjection, ...] = ()
    barrier_projection: Optional[BarrierProjection] = None


@dataclass(frozen=True)
class PipelineScheduleWitness:
    source_loop: str
    iterations: int
    statements: tuple
    async_stages: tuple
    relations: tuple
    coordinate_rule: str = 'physical_epoch = logical_iteration + compiler_stage'
    limitation: str = ('Only necessary wait-completion conditions are projected, not the complete physical issue schedule. '
                      'Copies are restricted to stage zero and synchronous GEMMs to one common maximum stage; '
                      'an empty target domain means exhaustion, not a not-yet-started stage. '
                      'The default periodic macro boundary remains an approximation, not a literal prologue/drain trace.')


@dataclass(frozen=True)
class BoundaryProjection:
    actor: str
    source_first: tuple
    source_last: tuple
    template: tuple
    occurrence_mappings: tuple
    source_iterations: int
    template_iterations: int
    work_changes: tuple = ()
    source_initializations: tuple = ()
    policy: str = "reported_boundary_cost_approximation"
    limitation: str = ("The uniform template can add work and constraints. Its first/last values are not "
                       "claimed equivalent; the default macro boundary estimate is not a source event trace.")
