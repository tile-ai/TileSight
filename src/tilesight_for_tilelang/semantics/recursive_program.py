"""Consume interpreted structure into neutral operations, without reinterpreting TIR.

Returns facts and concrete unprojected semantics for the single public parser.
It does not infer latency from a partial execution tree.
"""
from dataclasses import dataclass

from .contracts import EffectRecord, LoopN, LoopOccurrence
from .dependencies.domains import box_key, covers, domain_gaps
from .dependencies.evaluation_scope import scope_for
from .dependencies.ordinary_input import _role_participation
from .dependencies.participation import ELEMENT_KINDS
from .dependencies.regions import _same
from .structure import WS_SCOPE_ATTRIBUTE
from .dependencies.scalars import eligible
from .source_loops import source_loop


@dataclass(frozen=True)
class StructuralEventConsumption:
    event_id: int
    basis: str


@dataclass(frozen=True)
class MetadataConsumption:
    source: object
    name: str
    basis: str


@dataclass(frozen=True)
class RecursiveProgramInput:
    walked: tuple
    product_keys: tuple
    events: tuple
    loop_occurrences: tuple
    grid: tuple
    grid_tags: tuple
    thread_axis: object
    gaps: tuple
    pending_effects: tuple = ()
    bindings: tuple = ()
    metadata: tuple = ()
    cta_swizzle: object = None
    construction_missing: tuple = ()

    def protocol_gaps(self, emitted):
        """Pending synchronization is closed only by actual target coverage."""
        return effect_coverage_gaps(self.pending_effects, emitted.protocol)

    def prepare(self, capture, adapter):
        """One normalization handoff; never substitute a narrowed leaf launch."""
        if self.construction_missing:
            return None
        from .program import prepare_program
        vocabulary = adapter.vocabulary
        vocabulary.grid = list(self.grid)
        vocabulary.grid_tags = dict(self.grid_tags)
        vocabulary.thread_var = self.thread_axis.variable
        vocabulary.thread_extent = self.thread_axis.extent
        vocabulary.loop_occurrences = list(self.loop_occurrences)
        vocabulary.ws = (any(role is not None for role, _ in self.walked)
                         or any(m.name == WS_SCOPE_ATTRIBUTE for m in self.metadata))
        program = prepare_program(capture, vocabulary, list(self.walked), cta_swizzle=self.cta_swizzle)
        program.pending_source_effects = self.pending_effects
        program.source_limitations = self.gaps
        if any(m.name == "layout_map" for m in self.metadata):
            program.notes.append("Source layout_map retained as physical-layout metadata; "
                                 "register distribution and shared-bank conflicts are outside this tile-level model.")
        return program


def effect_coverage_gaps(expected, protocol):
    """Report source coverage only; never an eligibility decision."""
    coverage = () if protocol is None else protocol.coverage
    keys = [(c.event_id, c.effect_index) for c in coverage]
    gaps = []
    if len(keys) != len(set(keys)) or set(keys) != set(expected):
        gaps.append("recursive_effect_coverage_not_exact")
    if any(c.treatment == "uninterpreted" for c in coverage):
        gaps.append("recursive_effect_coverage_uninterpreted")
    projection = None if protocol is None else protocol.barrier_projection
    if projection is not None and (projection.status == "unresolved" or
            projection.status != "not_selected" and projection.gaps):
        gaps.append("recursive_barrier_projection_incomplete")
    return tuple(gaps)


def lower_program(source, aggregation, adapter):
    """Select live products by exact invocation identity in original tree order.

    Element counting is consumed only using aggregation records. Temporal
    iteration remains a loop. Unhandled choices/effects are retained as gaps,
    not flattened into an apparently complete sequence.
    """
    collector = adapter.vocabulary._events()
    gaps = list(source.reasons) + list(aggregation.gaps)
    events = {e.event_id: e for group in source.events.values() for e in group}
    if len(events) != sum(map(len, source.events.values())):
        raise RuntimeError("recursive_duplicate_event_identity")
    if set(events) != {event.event_id for event in collector.events}:
        raise RuntimeError("recursive_collector_event_inventory_mismatch")
    for event_id, event in events.items():
        if event_id >= len(collector.events) or collector.events[event_id] is not event:
            raise RuntimeError("recursive_collector_event_identity_mismatch")
        expected = {(event_id, i) for i in range(len(event.products))}
        if {key for key in source.originals if key[0] == event_id} != expected:
            raise RuntimeError("recursive_event_product_inventory_mismatch")
    aggregates = {p.key: p for p in aggregation.products}
    if len(aggregates) != len(aggregation.products):
        raise RuntimeError("recursive_duplicate_aggregate_identity")
    consumed, seen_events, ledger, loops, live_ids = [], set(), [], [], set()
    pending_effects = []
    visited, consumed_structures, metadata = [], set(), []
    construction_missing = []
    def missing(kind, source, reason):
        construction_missing.append({'kind': kind,
            'source': None if source is None else source.node_id, 'reason': reason})
    wrappers = {"block_realize", "block", "attribute", "sequence", "identity"}

    def same_axes(left, right):
        return len(left) == len(right) and all(
            a.source == b.source and _same(a.variable, b.variable)
            and (a.start, a.extent, a.execution) == (b.start, b.extent, b.execution)
            for a, b in zip(left, right))

    def visit(node, element_axes=()):
        visited.append(node)
        if node.domain.empty and node.interpretation_status == "empty":
            # Hydration never produces events or products for an inactive arm.
            if node.event_ids or node.products:
                raise RuntimeError("recursive_inactive_work_or_event")
            for _, child in node.children:
                visit(child, element_axes)
            return []
        for gap in node.gaps:
            if node.kind == "block" and gap == "block_effect_deferred:layout_map":
                metadata.append(MetadataConsumption(node.source, "layout_map", "outside_physical_layout_model"))
            elif (node.kind == "block" and gap == "block_effect_deferred:barrier_init"
                  and any(d.source == node.source for d in collector.declarations)):
                metadata.append(MetadataConsumption(node.source, "barrier_init", "declaration_protocol_pending"))
            else:
                gaps.append(gap)
        gaps.extend(domain_gaps(node.domain))
        if node.interpretation_status != "interpreted":
            gaps.append("recursive_node_not_interpreted:" + node.source.node_id)
            missing('structure', node.source, 'active structure has no interpreted representation')
        elif (node.kind == "attribute" and node.syntax is not None
              and node.syntax.attribute("attr_key") == WS_SCOPE_ATTRIBUTE):
            metadata.append(MetadataConsumption(node.source, WS_SCOPE_ATTRIBUTE,
                                                "roles_from_body_thread_domains"))
        for event_id in node.event_ids:
            event = events.get(event_id)
            if event is None or event.source != node.source or event_id in seen_events:
                raise RuntimeError("recursive_event_binding_not_exact")
            seen_events.add(event_id)
            if event.effects:
                if all(isinstance(effect, EffectRecord) for effect in event.effects):
                    pending_effects.extend((event_id, i) for i in range(len(event.effects)))
                else:
                    gaps.append("recursive_effect_not_consumed:" + str(event_id))
            elif not event.products:
                if node.kind in wrappers | {"loop", "branch", "selector"}:
                    ledger.append(StructuralEventConsumption(event_id, "interpreted_no_work_structure"))
                elif node.kind == "binding":
                    pass  # Accounted through its actual uses below.
                elif (node.kind == "store" and node.interpretation_status == "interpreted" and not node.gaps
                      and eligible(node.syntax.statement.buffer, node.domain.expression_context)
                      and adapter.vocabulary._control_store(node.syntax.statement)):
                    ledger.append(StructuralEventConsumption(event_id, "interpreted_control_state"))
                else:
                    gaps.append("recursive_zero_product_semantics_not_consumed:" + str(event_id))

        if node.kind not in wrappers | {"loop", "store", "evaluate", "branch", "selector", "binding"}:
            gaps.append("recursive_structure_not_consumed:" + node.kind)
            missing('structure', node.source, 'no target constructor for ' + node.kind)
        if node.kind in ("branch", "selector"):
            valid = _consumable_branch(node) if node.kind == "branch" else _consumable_selector(node)
            if valid:
                consumed_structures.add(id(node))
            else:
                gaps.append("recursive_" + node.kind + "_not_consumed:" + node.source.node_id)
                missing('structure', node.source, 'no execution-preserving target for ' + node.kind)
        axis = node.introduced_axis if node.kind == "loop" else None
        counted = element_axes + (axis,) if axis is not None and axis.execution in ELEMENT_KINDS else element_axes
        items = []
        for original in node.products:
            key = source.products.get(id(original))
            record = aggregates.get(key)
            if (key is None or source.originals.get(key) is not original
                    or key[0] not in node.event_ids
                    or record is not None and (record.original is not original or record.source != node.source)):
                raise RuntimeError("recursive_product_binding_not_exact")
            if key in consumed:
                raise RuntimeError("recursive_product_consumed_twice")
            if (counted and record is None or
                    record is not None and not same_axes(counted, record.consumed_axes)):
                gaps.append("recursive_element_counting_not_exact")
                missing('operation', node.source, 'element execution count has no target representation')
                continue
            try:
                live = collector.live_product(*key)
            except KeyError:
                raise RuntimeError("recursive_live_product_missing") from None
            snapshots = collector.original_products.get(key[0], ())
            if key[1] >= len(snapshots) or snapshots[key[1]] is not original:
                raise RuntimeError("recursive_collector_identity_mismatch")
            if id(live) in live_ids:
                raise RuntimeError("recursive_live_product_consumed_twice")
            event = events[key[0]]
            if not _role_participation(node.domain, event.participation):
                gaps.append("recursive_role_domain_not_exact")
                missing('operation', node.source, 'target participation is unavailable')
                continue
            declared = adapter.launch_axes.get("threadIdx.x")
            if declared is None:
                missing('launch', node.source, 'physical thread extent is unavailable')
                continue
            interval = event.participation.physical_threads
            role = None if interval == (declared.start, declared.start + declared.extent) else interval
            consumed.append(key)
            live_ids.add(id(live))
            items.append((role, live))
        for _, child in node.children:
            items.extend(visit(child, counted))
        if axis is not None and axis.execution not in ELEMENT_KINDS:
            if axis.execution != "temporal" or node.selection is not None or node.syntax is None:
                gaps.append("recursive_loop_execution_not_consumed")
                missing('structure', node.source, 'loop execution has no target representation')
            else:
                consumed_structures.add(id(node))
                if axis.extent == 0 and not items:
                    return []
                original_loop = source_loop(node.syntax, axis.start, axis.extent)
                stages = dict(node.syntax.attribute("annotations", {}) or {}).get("tl_pipelined_num_stages")
                roles = {role for role, _ in items}
                if len(roles) > 1:
                    gaps.append("recursive_loop_contains_multiple_roles")
                    missing('structure', node.source, 'one temporal loop cannot be assigned to multiple target roles')
                loop = LoopN(adapter.axis_names[axis.variable], axis.extent,
                             int(stages) if stages is not None else None,
                             body=[item for _, item in items], sources=(node.source,))
                loop._start = axis.start
                loops.append(LoopOccurrence(original_loop, loop))
                return [(next(iter(roles)) if len(roles) == 1 else None, loop)]
        return items

    walked = tuple(visit(source.root))
    from .recursive_bindings import consume_bindings
    bindings, binding_gaps = consume_bindings(visited, source.root.syntax, events, consumed_structures,
                                            values=adapter.values)
    gaps.extend(binding_gaps)
    for event_id in dict.fromkeys(b.binding_event for b in bindings):
        basis = ("interpreted_data_definition_uses" if any(b.binding_event == event_id
                 and b.basis == "captured_data_value_use" for b in bindings)
                 else "interpreted_control_definition_uses")
        ledger.append(StructuralEventConsumption(event_id, basis))
    if set(consumed) != set(source.originals):
        gaps.append("recursive_product_inventory_not_consumed")
        missing('operation', None, 'not all source products have an actual neutral operation')
    if seen_events != set(events):
        raise RuntimeError("recursive_event_inventory_not_consumed")
    axes = adapter.launch_axes
    thread = axes.get("threadIdx.x")
    if thread is None:
        gaps.append("recursive_launch_thread_missing")
        missing('launch', None, 'threadIdx.x is required by the neutral constructor')
    grid = tuple((a.variable, adapter.axis_names[a.variable], a.extent)
                 for tag, a in sorted(axes.items()) if tag.startswith("blockIdx."))
    tags = tuple((a.variable, tag) for tag, a in axes.items() if tag.startswith("blockIdx."))
    if not grid:
        gaps.append("recursive_launch_grid_missing")
        missing('launch', None, 'launch grid is required by the neutral constructor')
    from .dispatch_projection import select_dispatch
    swizzle, dispatch_gaps = select_dispatch(visited, axes)
    gaps.extend(dispatch_gaps)
    if dispatch_gaps:
        missing('launch', None, 'source CTA coordinate mapper has no launch-wide target representation')
    if swizzle is not None and not dispatch_gaps:
        metadata.append(MetadataConsumption(swizzle.source, "threadblock_swizzle_pattern",
                                            "launch_coordinate_scope_selected"))
    return RecursiveProgramInput(walked, tuple(consumed), tuple(ledger), tuple(loops),
                                 grid, tags, thread, tuple(dict.fromkeys(gaps)), tuple(pending_effects),
                                 bindings, tuple(metadata), swizzle, tuple(construction_missing))


def _consumable_selector(node):
    """A recorded selection executes once; it is not a counted temporal loop."""
    if node.selection is None or node.introduced_axis is None or len(node.children) != 1:
        return False
    child = node.children[0][1]
    return (not child.domain.empty and not domain_gaps(child.domain)
            and len(child.domain.selections) == len(node.domain.selections) + 1
            and all(a is b for a, b in zip(child.domain.selections[:-1], node.domain.selections))
            and child.domain.selections[-1] is node.selection
            and _same(node.selection.variable, node.introduced_axis.variable))


def _consumable_branch(node):
    """Consume checked coverage, not predicate syntax or presence of work.

    A single whole-domain arm or a physical x-thread partition can retain the
    existing neutral structure. General coherent choices need a conditional
    consumer and are deliberately not flattened here.
    """
    active = [child for _, child in node.children if not child.domain.empty]
    arm_names = [role for role, child in node.children if not child.domain.empty and not (
        child.kind == "identity" and not child.event_ids and not child.products
        and not child.children and not child.gaps)]
    if len(arm_names) != len(set(arm_names)):
        return False  # A disjoint union is not multiple independent collective roles.
    if (not active or any(child.interpretation_status != "interpreted" for child in active)
            or not covers([child.domain for child in active], node.domain)):
        return False
    outer = scope_for(node.domain)
    for child in active:
        scope = scope_for(child.domain)
        if (len(scope.axes) != len(outer.axes)
                or len(scope.selections) != len(outer.selections)
                or not all(a is b for a, b in zip(scope.selections, outer.selections))):
            return False
        for a, b in zip(scope.axes, outer.axes):
            if (a.source != b.source or not _same(a.variable, b.variable)
                    or (a.start, a.extent, a.execution, a.physical_tag) !=
                       (b.start, b.extent, b.execution, b.physical_tag)):
                return False
        # Only a physical role split can be represented by concurrent streams.
        x = next((a.variable for a in outer.axes if a.physical_tag == "threadIdx.x"), None)
        if box_key(child.domain, exclude=x) != box_key(node.domain, exclude=x):
            return False
    return True
