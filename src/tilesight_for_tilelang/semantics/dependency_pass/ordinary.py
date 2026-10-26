"""Native recursive ordinary transfer; candidates are not scheduling edges.

The structure/query owners provide expressions and participation. This module
does not evaluate workload, replay kernels, or consult legacy inference.
"""
from dataclasses import dataclass, replace

from ...progress import fact
from ..call_descriptions import CALL_DESCRIPTIONS
from ..operations import TILE_FAMILIES, _SFU, _CUDA_CALLS, _LEAF_CALLS, ADDRESS_CALLS
from .access_maps import normalize_access
from .contracts import DependencyIssue, DependencyRelation
from .geometry import Box, Conditions
from .regional import AccessEvent, FrontierItem, Participants, OrderingBasis, participant_intersection, overlap
from .transfer import RegionalSummary, event_summary, compose, qualify, optional_summary
from .relative import Affine, IntervalMap, SymbolicRegion
from .loop_closure import BoundaryPiece, LoopBoundary, close_loop
from .ranges import affine_envelope, contextual_domains
from .event_projection import project_conflict, boundary_selectors
from .expression_reads import expression_read_policy, ReadActivation
from .synchronization import SynchronizationIndex, is_synchronization


def _nodes(node):
    yield node
    for _, child in node.children:
        yield from _nodes(child)


def classify_ordinary_scope(structure, endpoints):
    """Structural scan routing only; never solve barrier generations here."""
    handoffs = tuple(e.endpoint_id for e in endpoints if any(token in e.site.name for token in
        ('mbarrier', 'named_barrier', 'barrier_arrive', 'barrier_wait', 'arrive_barrier')))
    partitions = [n for n in _nodes(structure.normalized_root) if n.domain_fact is not None and
                  n.domain_fact.classification == 'participant_partition']
    marked = [g.marker.node_id for g in structure.ws_groups]
    if marked:
        return dict(status='skipped_ws', basis='compiler_ws_marker', scopes=marked, endpoints=list(handoffs))
    matched = [n.source.node_id for n in partitions if any(
        e.endpoint_id in handoffs and e.node.occurrence[:len(n.occurrence)] == n.occurrence for e in endpoints)]
    if matched:
        return dict(status='skipped_ws', basis='participant_partition_with_role_handoff',
                    scopes=matched, endpoints=list(handoffs))
    if handoffs:
        return dict(status='unclassified_ws', basis='role_handoff_without_classified_partition',
                    scopes=[], endpoints=list(handoffs))
    return dict(status='ordinary', basis='no_ws_marker_or_role_handoff', scopes=[], endpoints=[])


def _integer(value):
    return value if type(value) is int else int(value) if type(value).__name__ == 'IntImm' else None


def _may_choice(node):
    """A retained ordinary choice, not an unresolved physical thread partition."""
    classification = node.domain_fact.classification if node.domain_fact else None
    return (node.kind in ('branch', 'execution_group') and node.participation is None and
            classification not in ('uniform', 'participant_partition'))


def participation(node):
    """Read complete physical thread domains from the immutable context snapshot."""
    axes = sorted((a for a in node.context.axes if a.execution == 'thread'), key=lambda a: a.physical_tag or '')
    if not axes:
        return Participants('implicit_single_issuer', Box(((0, 1),)))
    tables = dict(node.context.expressions.tables)
    ranges, values = dict(tables.get('ranges', ())), dict(tables.get('vmap', ()))
    bounds, tags = [], []
    for axis in axes:
        tags.append(axis.physical_tag or axis.source.node_id)
        selected = _integer(values.get(axis.variable))
        bound = ranges.get(axis.variable)
        lo = selected if selected is not None else _integer(bound.min) if bound is not None else axis.numeric_minimum
        size = 1 if selected is not None else _integer(bound.extent) if bound is not None else axis.numeric_extent
        if lo is None or size is None or size < 0 or node.status == 'unknown_context':
            return Participants('|'.join(tags), None)
        bounds.append((lo, lo + size))
    return Participants('|'.join(tags), Box(tuple(bounds)))


@dataclass(frozen=True)
class NativeSummary:
    regional: RegionalSummary = RegionalSummary()
    issue_state: RegionalSummary = RegionalSummary()
    opaque: bool = False
    events: tuple = ()  # Scoped effects for concurrent-arm conflicts, not reaching-version search.

    @property
    def first(self):
        return tuple(f.event.endpoint for f in self.issue_state.first_writes)

    @property
    def last(self):
        return tuple(f.event.endpoint for f in self.issue_state.writers)


def analyze_ordinary(structure, endpoints, projection, scalar_accesses=()):
    route = classify_ordinary_scope(structure, endpoints)
    report = dict(execution_status='not_run', routing=route, scopes=[], candidates=[], loops=[],
                  explicit_synchronization=[], branch_exits=[])
    if route['status'] != 'ordinary':
        return report, (), ()
    report['execution_status'] = 'completed'
    activations, report['expression_reads'] = expression_read_policy(structure, endpoints)
    synchronization = SynchronizationIndex(structure, endpoints, participation, activations)

    def activation(endpoint_id):
        return activations.get(endpoint_id, ReadActivation())

    def may_execute(endpoint_id):
        return activation(endpoint_id).state == 'may_read'

    issues, relations, activation_scopes = [], [], {}
    by_id = {e.endpoint_id: e for e in endpoints}
    by_node, maps = {}, {}
    for endpoint in endpoints:
        by_node.setdefault(endpoint.node.occurrence, []).append(endpoint)
    for access in projection.accesses:
        maps[access.access_ref] = normalize_access(access, by_id[access.endpoint_id], structure.queries.index)
    symbols = {s.variable: s.symbol_id for s in structure.queries.index.symbols}
    tree_nodes = tuple(_nodes(structure.normalized_root))
    envelopes = {ref: affine_envelope(m.region, contextual_domains(m.endpoint, structure.queries.index))
                 for ref, m in maps.items()}
    scalar_by_endpoint, scalar_owners = {}, {}
    for access in scalar_accesses:
        scalar_by_endpoint.setdefault(access.endpoint, []).append(access)
        if access.mode == 'write':
            scalar_owners[access.instance] = by_id[access.endpoint].node
    fields = ('entry_reads', 'first_writes', 'writers', 'readers')

    def issue(code, node, ids=(), explanation=''):
        item = DependencyIssue(code, node.source.node_id, tuple(ids), explanation or code)
        if item not in issues:
            issues.append(item)

    def common_order(source, target, query):
        return OrderingBasis('common_participants', 'ordinary statement/program order only')

    def statement_ordering(source, target, query):
        return synchronization.witness(source, target) or common_order(source, target, query)

    def absent_order(source, target, query):
        return None

    def region(item):
        original = maps[item.event.access_ref].region
        if item.event.view != original.view:
            return SymbolicRegion(original.storage, None, original.dimensions,
                                  (*original.reasons, 'repeated_footprint_unresolved'))
        if item.box is not None:
            return replace(original, dimensions=tuple(IntervalMap(Affine(constant=a), b-a) for a, b in item.box.bounds))
        return original

    def candidate(source, target, kind, node, geometry, ordering, **extra):
        report['candidates'].append(dict(source=source.event.endpoint, target=target.event.endpoint, kind=kind,
            scope=node.source.node_id, occurrence=list(node.occurrence),
            source_access=source.event.access_ref, target_access=target.event.access_ref,
            source_participants=fact(source.participants), target_participants=fact(target.participants),
            source_conditions=fact(source.conditions), target_conditions=fact(target.conditions),
            source_may_read=source.event.may_read, target_may_read=target.event.may_read,
            source_optional=source.optional, target_optional=target.optional,
            geometry=geometry, ordering=fact(ordering), **extra))
        return report['candidates'][-1]

    def expression_order(source, target, query):
        a, b = by_id[source.event.endpoint], by_id[target.event.endpoint]
        before, after = a.site.expression_path, b.site.expression_path
        if (a.endpoint_id == b.endpoint_id or
                len(before) > len(after) and before[:len(after)] == after or
                b.site.kind == 'store' and before and (before[0] == 'value' or before[0].startswith('index:'))):
            return OrderingBasis('common_participants', 'operand evaluation or same-operation read-modify-write')
        return None

    def join(left, right, node, *, statement_order=True, memory_order=None):
        ordering = (memory_order or (statement_ordering if statement_order else absent_order)) if not (left.opaque or right.opaque) else absent_order
        version_ordering = (memory_order or (common_order if statement_order else absent_order)) if not (left.opaque or right.opaque) else absent_order
        combined = compose(left.regional, right.regional, ordering, version_ordering=version_ordering)
        for c in combined.conflicts[len(left.regional.conflicts) + len(right.regional.conflicts):]:
            row = candidate(c.source, c.target, c.kind, node, c.overlap.certainty, c.ordering,
                      overlap=fact(c.overlap), iteration_scope='same_body', selection='candidate')
            relation, reason = project_conflict(c, by_id[c.source.event.endpoint],
                by_id[c.target.event.endpoint], tree_nodes, 'ordinary:' + str(len(relations)))
            row['event_projection'] = 'emitted' if relation else 'pending'
            row['projection_reason'] = reason
            if relation is not None:
                relations.append(relation)
            elif reason == 'cross_loop_shared_waw_deferred':
                issue(reason, node, (c.source.event.endpoint, c.target.event.endpoint))
        issue_state = compose(left.issue_state, right.issue_state, version_ordering) if statement_order else union((left, right)).issue_state
        if statement_order and not (left.opaque or right.opaque):
            for source_piece in left.issue_state.writers:
                for target_piece in right.issue_state.first_writes:
                    a, b = source_piece.event.endpoint, target_piece.event.endpoint
                    source, target = by_id[a], by_id[b]
                    status, box = participant_intersection(source_piece.participants, target_piece.participants)
                    conditions = source_piece.conditions.intersect(target_piece.conditions)
                    if conditions is None:
                        continue
                    if status == 'overlap' and a != b:
                        selectors = boundary_selectors(source, target, tree_nodes)
                        same_execution = selectors == ()
                        if not same_execution and not selectors:
                            issue('scope_exit_event_projection_pending', node, (a, b))
                        relations.append(DependencyRelation('ordinary:' + str(len(relations)), a, b,
                            'issue', 'issue', 'issue_order', 'same_execution' if same_execution else 'scope_boundary' if selectors else 'unresolved',
                            'precise' if same_execution and not (may_execute(a) or may_execute(b) or
                                source_piece.optional or target_piece.optional) else 'conservative',
                            'ordinary_sequence_common_participants', conditions=(dict(
                                participants=fact(box), frame=participation(source.node).frame,
                                choices=fact(conditions),
                                source_may_execute=may_execute(a), target_may_execute=may_execute(b),
                                source_optional=source_piece.optional, target_optional=target_piece.optional,
                                source_predicates=fact(source.node.context.predicates),
                                target_predicates=fact(target.node.context.predicates),
                                scope=node.source.node_id),), boundaries=selectors or ()))
                    elif status == 'unknown':
                        issue('issue_participation_unresolved', node, (a, b))
        return NativeSummary(combined, issue_state, left.opaque or right.opaque, left.events + right.events)

    def union(summaries):
        def merged(attribute):
            return RegionalSummary(*(tuple(item for s in summaries for item in getattr(getattr(s, attribute), field))
                                     for field in (*fields, 'conflicts')))
        return NativeSummary(merged('regional'), merged('issue_state'), any(s.opaque for s in summaries),
                             tuple(e for s in summaries for e in s.events))

    def leaf(node, inherited_opaque=False):
        state = NativeSummary(opaque=inherited_opaque)
        ids = []
        for endpoint in by_node.get(node.occurrence, ()):
            site, opaque = endpoint.site, False
            policy = activation(endpoint.endpoint_id)
            if policy.state == 'inactive':
                continue
            desc = CALL_DESCRIPTIONS.get(site.name)
            if is_synchronization(site):
                record = synchronization.records.get(endpoint.endpoint_id)
                if record is not None:
                    report['explicit_synchronization'].append(record)
                    if record['projection'] == 'pending':
                        issue('synchronization_projection_pending', node, (endpoint.endpoint_id,), record['reason'])
            elif site.kind == 'call' and not (site.name in TILE_FAMILIES or site.name in _SFU or
                    site.name in _CUDA_CALLS or site.name in _LEAF_CALLS or site.name in ADDRESS_CALLS or
                    desc and desc.category not in ('external', 'control')):
                issue('operation_effect_unresolved', node, (endpoint.endpoint_id,))
                opaque = True
            if site.guards and policy.state == 'retained':
                issue('operation_guard_retained', node, (endpoint.endpoint_id,))
                opaque = True
            current = NativeSummary(opaque=opaque)
            for access in scalar_by_endpoint.get(endpoint.endpoint_id, ()):
                event = AccessEvent(endpoint.endpoint_id, access.reference, access.instance, access.instance,
                    access.mode, Box(((0, 1),)), participation(node), private=True, logical_value=True,
                    may_read=may_execute(endpoint.endpoint_id) and access.mode == 'read')
                current = join(current, NativeSummary(event_summary(event), events=(FrontierItem.initial(event),)),
                               node, statement_order=False, memory_order=expression_order)
            for ref in endpoint.access_refs:
                mapped = maps[ref]
                access, r = mapped.access, mapped.region
                mode = access.description.mode
                if mode == 'intent':
                    continue
                modes = ('read', 'write') if mode in ('read_write', 'conditional_read_write') else (mode,)
                pending_effect = mode == 'conditional_read_write'
                if access.description.effects:
                    modes, pending_effect = [], False
                    for index, effect in enumerate(access.description.effects):
                        selector = access.effect_selectors[index] if index < len(access.effect_selectors) else None
                        if effect.selector is None:
                            modes.append(effect.mode)
                        elif selector is not None and selector.status == 'constant' and (
                                type(selector.value) in (int, bool) or type(selector.value).__name__ == 'IntImm') and int(selector.value) in (0, 1):
                            if bool(int(selector.value)) == effect.polarity:
                                modes.append(effect.mode)
                        else:
                            modes.append(effect.mode)
                            pending_effect = True
                if pending_effect:
                    issue('conditional_access_effect_retained', node, (endpoint.endpoint_id,))
                    current = replace(current, opaque=True)
                box = None
                if r.frame_basis and not r.reasons and all(isinstance(d.start, Affine) and not d.start.terms and
                        d.extent is not None and not d.reasons for d in r.dimensions):
                    box = Box(tuple((d.start.constant, d.start.constant+d.extent) for d in r.dimensions))
                buf = access.description.buffer
                private = buf is not None and str(buf.scope()).startswith(('local', 'wmma.accumulator', 'wmma.matrix'))
                for direction in modes:
                    if direction not in ('read', 'write'):
                        issue('access_effect_unresolved', node, (endpoint.endpoint_id,))
                        current = replace(current, opaque=True)
                        continue
                    event = AccessEvent(endpoint.endpoint_id, ref, r.storage, r.view, direction, box,
                                        participation(node), private=private, envelope=envelopes[ref].box,
                                        may_read=may_execute(endpoint.endpoint_id) and direction == 'read')
                    current = join(current, NativeSummary(event_summary(event), events=(FrontierItem.initial(event),)),
                                   node, statement_order=False, memory_order=expression_order)
            state = join(state, current, node, statement_order=False, memory_order=expression_order)
            ids.append(endpoint.endpoint_id)
        sites = tuple(e for e in by_node.get(node.occurrence, ()) if activation(e.endpoint_id).state != 'inactive')
        if not state.opaque:
            for source in sites:
                path = source.site.expression_path
                parents = [target for target in sites if target is not source and
                    path[:len(target.site.expression_path)] == target.site.expression_path]
                if not parents and path and (path[0] == 'value' or path[0].startswith('index:')):
                    parents = [target for target in sites if target.site.kind in ('store', 'scalar_definition')]
                if parents:
                    target = max(parents, key=lambda e: len(e.site.expression_path))
                    relations.append(DependencyRelation('ordinary:' + str(len(relations)), source.endpoint_id,
                        target.endpoint_id, 'completion', 'start', 'RAW', 'same_execution',
                        'conservative' if may_execute(source.endpoint_id) or may_execute(target.endpoint_id) else 'precise',
                        'expression_operand_value', conditions=(dict(scope=node.source.node_id,
                        source_may_execute=may_execute(source.endpoint_id), target_may_execute=may_execute(target.endpoint_id),
                        participants=fact(participation(node)), predicates=fact(node.context.predicates)),)))
        # Synthetic private state represents issue positions only, not memory.
        issuers = tuple(FrontierItem.initial(AccessEvent(e, e, 'issue-order', 'issuer-domain', 'write',
            Box(((0, 1),)), participation(node), private=True)) for e in ids)
        return replace(state, issue_state=RegionalSummary(first_writes=issuers, writers=issuers))

    def visit(node, inherited_opaque=False):
        start = len(report['candidates'])
        if node.status == 'inactive' or node.context.empty:
            state = NativeSummary()
        else:
            uncertain = (inherited_opaque or node.status == 'unknown_context' or node.kind == 'unsupported' or
                         node.domain_fact is not None and node.domain_fact.classification not in ('uniform', 'participant_partition')
                         and not _may_choice(node))
            own = leaf(node, uncertain)
            own = replace(own, opaque=own.opaque or uncertain)
            children = [(role, child, visit(child, uncertain)) for role, child in node.children]
            if node.kind in ('branch', 'domain_group', 'execution_group'):
                arms = []
                classification = node.domain_fact.classification if node.domain_fact else 'unresolved'
                for role, child, summary in children:
                    if _may_choice(node):
                        members = [e.endpoint_id for e in endpoints
                                   if e.node.occurrence[:len(child.occurrence)] == child.occurrence]
                        branch = dict(scope=node.source.node_id, occurrence=list(node.occurrence), arm=role)
                        for endpoint_id in members:
                            activation_scopes.setdefault(endpoint_id, []).append(branch)
                        report['branch_exits'].append(dict(**branch, endpoints=members,
                            policy='may_effect_union_not_mandatory_overwrite',
                            execution_condition=fact(node.execution_condition),
                            predicates=fact(child.context.predicates)))
                        summary = replace(summary, regional=optional_summary(summary.regional),
                                          issue_state=optional_summary(summary.issue_state),
                                          events=optional_summary(RegionalSummary(writers=summary.events)).writers)
                    elif classification == 'uniform':
                        condition = Conditions(((node.source.node_id + ':' + str(node.occurrence), role == 'then'),))
                        qualified = qualify(RegionalSummary(writers=summary.events), condition).writers
                        summary = replace(summary, regional=qualify(summary.regional, condition),
                                          issue_state=qualify(summary.issue_state, condition), events=qualified)
                    arms.append(summary)
                state = union(arms)
                if classification == 'participant_partition' or _may_choice(node):
                    # These arms can execute concurrently. Compare scoped effects,
                    # not just their last writes: another arm can observe an interim write.
                    for i, left in enumerate(arms):
                        for right in arms[i+1:]:
                            for a in left.events:
                                for b in right.events:
                                    if a.event.mode == b.event.mode == 'read':
                                        continue
                                    if _may_choice(node):
                                        # Unknown decisions may differ across threads. Private
                                        # instances (or a known single issuer) cannot alias across arms.
                                        same_singleton = (a.participants == b.participants and
                                            a.participants.box is not None and
                                            all(hi-lo == 1 for lo, hi in a.participants.box.bounds))
                                        if a.event.private and b.event.private or same_singleton:
                                            continue
                                    related = overlap(a, b)
                                    if related is not None:
                                        kind = 'WAW' if a.event.mode == b.event.mode else 'RAW' if a.event.mode == 'write' else 'WAR'
                                        row = candidate(a, b, kind, node, related.certainty, None,
                                                  iteration_scope='unresolved', selection='unordered_concurrent',
                                                  overlap=fact(related))
                                        if _may_choice(node):
                                            row.update(event_projection='pending',
                                                projection_reason='branch_cross_thread_order_unresolved')
                                            issue('branch_cross_thread_order_unresolved', node,
                                                  explanation='Arm decisions may differ across threads; no cross-arm order asserted.')
                if classification not in ('uniform', 'participant_partition') and not _may_choice(node):
                    issue('execution_condition_projection_pending' if node.execution_condition is not None else
                          'participant_relation_activation_unresolved' if node.participation is not None
                          else 'branch_relation_activation_unresolved', node)
                    state = replace(state, opaque=True)
                state = join(own, state, node, statement_order=False)
            else:
                state = own
                for _, _, child in children:
                    state = join(state, child, node)
            if node.status == 'unknown_context' or node.kind == 'unsupported':
                issue('scope_effect_or_activation_unresolved', node)
                state = replace(state, opaque=True)
            if node.loop is not None and node.loop.execution == 'temporal':
                axis = symbols.get(node.loop.variable)
                if axis is None:
                    issue('loop_symbol_identity_unavailable', node)
                    state = replace(state, opaque=True)
                else:
                    boundary = LoopBoundary(*(tuple(BoundaryPiece(field + ':' + str(i), f, region(f))
                        for i, f in enumerate(getattr(state.regional, field)) if not f.event.logical_value) for field in fields))
                    closed = close_loop(boundary, axis, trip_count=node.loop.numeric_extent,
                        ordering=absent_order if state.opaque else common_order)
                    for c in closed.carries:
                        candidate(c.source.frontier, c.target.frontier, c.kind, node, c.geometry, c.ordering,
                            iteration_scope='relative', axis=axis, distances=fact(c.family),
                            selection=c.selection, reasons=list(c.reasons))
                    report['loops'].append(dict(scope=node.source.node_id, occurrence=list(node.occurrence),
                        axis=axis, minimum=fact(node.loop.minimum), extent=fact(node.loop.extent),
                        carries=len(closed.carries), incoming_reads=[dict(access=r.piece.frontier.event.access_ref,
                        may_read=r.piece.frontier.event.may_read,
                        first=r.first, stop=r.stop, reason=r.reason) for r in closed.incoming_reads],
                        transfer='repeated_body', opaque_effect=state.opaque))
                    if node.loop.numeric_extent == 0:
                        state = NativeSummary()
                    else:
                        if node.loop.numeric_extent is None:
                            active = Conditions((('loop-entered:' + node.source.node_id + ':' + str(node.occurrence), True),))
                            state = replace(state, regional=qualify(state.regional, active),
                                issue_state=qualify(state.issue_state, active),
                                events=qualify(RegionalSummary(writers=state.events), active).writers)
                            report['loops'][-1]['entry_condition'] = dict(identity=active.arms[0][0],
                                meaning='trip_count > 0; unchanged state otherwise')
                        # Export may-accesses of the whole loop, including reads
                        # overwritten inside the body. This is not a final-value
                        # summary and must not kill incoming versions.
                        def survives(f):
                            owner = scalar_owners.get(f.event.storage)
                            return owner is None or owner.occurrence[:len(node.occurrence)] != node.occurrence
                        accesses = tuple(f for f in state.events if survives(f))
                        if any(not f.event.logical_value and f.event.envelope is None and f.box is None for f in accesses):
                            issue('loop_exit_footprint_retained', node,
                                  explanation='Whole-loop access envelope unavailable; repeated symbolic transfer retained.')
                        def exported(f):
                            bound = f.event.envelope or f.box
                            return replace(f, box=None, event=replace(f.event, box=None, envelope=bound))
                        exported_accesses = tuple(exported(f) for f in accesses)
                        reads = tuple(f for f in exported_accesses if f.event.mode == 'read')
                        writes = tuple(f for f in exported_accesses if f.event.mode == 'write')
                        state = replace(state, regional=RegionalSummary(reads, writes, writes, reads,
                            state.regional.conflicts), events=exported_accesses)
                        report['loops'][-1]['export'] = 'whole_loop_may_accesses_not_final_versions'
        report['scopes'].append(dict(source=node.source.node_id, occurrence=list(node.occurrence), kind=node.kind,
            status=node.status, opaque_effect=state.opaque, first=list(state.first), last=list(state.last),
            frontiers={field: len(getattr(state.regional, field)) for field in fields},
            candidate_count=len(report['candidates'])-start))
        return state

    visit(structure.normalized_root)
    relations.extend(synchronization.relations())
    # Relations within an arm were built before its exit summary. Preserve their
    # original predicates and state explicitly that they apply only if executed.
    relations = [replace(r, conditions=(*r.conditions, dict(
        execution_applicability='when_endpoints_execute',
        source_branch_scopes=activation_scopes.get(r.source, []),
        target_branch_scopes=activation_scopes.get(r.target, []))))
        if r.source in activation_scopes or r.target in activation_scopes else r for r in relations]
    for identity, record in synchronization.records.items():
        if record['boundary_gaps']:
            issue('synchronization_scope_boundary_pending', by_id[identity].node, (identity,),
                  'Rendezvous retained; cross-loop instance selection is not yet interpreted.')
    if any(c.get('event_projection') != 'emitted' for c in report['candidates']):
        issue('data_event_projection_pending', structure.normalized_root,
              explanation='Qualified data/version candidates are reported separately; they are not completion edges.')
    return report, tuple(relations), tuple(issues)
