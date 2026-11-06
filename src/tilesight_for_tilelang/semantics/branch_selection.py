"""Choose an explicit structural scenario; never evaluate tensor computation.

The original definition inventory is shared, not rebuilt from pruned syntax.
Only structural joins acquire an occurrence-domain-specific choice. Numerical
selects, conditional stores and effect definitions keep their original meaning.
"""
from dataclasses import fields, replace

from .contracts import (BranchSelection, ContextNode, OperationLineageStep,
                        OperationProjection, PlacementTransition, QueryScenario,
                        SelectedStructureResult, StatementNode, StructureResult, StructureIssue)
from .context_traversal import normalize_context, _effective
from .expression_query import ExpressionResolver
from .scoped_context import restore_expressions
from .structure_pass import assemble_structure, structure_report, walk_structure
from .structure_queries import StructureQuerySession


class SelectionQueries(StructureQuerySession):
    def __init__(self, structure, lineage_parent=None):
        # Reuse stable source, symbol, use and reference IDs from structure.
        self.index = replace(structure.queries.index, scenario=QueryScenario())
        self.root_uses = structure.queries.root_uses
        self._roots = frozenset(self.root_uses)
        self._uses = {(u.source, u.operand): u for u in self.index.uses}
        self._results = {}
        self.selections = []
        self.exclusions = []
        self.projection = {}
        self.transitions = []
        self.lineage_parent = lineage_parent
        self.parent_transitions = {}
        for transition in getattr(lineage_parent, 'placement_transitions', ()):
            key = (transition.source, transition.current_route, transition.placement_role)
            self.parent_transitions.setdefault(key, []).append(transition)
        self.coordinates = {c.symbol_id: c for c in self.index.coordinates}
        self.coordinate_bindings = {}
        self.route_failures = {}
        self.representatives = {}
        self.exact_element_conditions = set()
        self.ws_anchors = tuple(n for n in walk_structure(structure.normalized_root) if n.ws is not None)
        self.ws_boundaries = frozenset(n.source for n in self.ws_anchors)
        self.original_nodes = tuple(walk_structure(structure.normalized_root))
        # A condition evaluation leaf aliases the SAME use/reference identities.
        aliases = tuple(replace(u, operand='value') for u in self.index.uses if u.operand == 'condition')
        self.index = replace(self.index, uses=self.index.uses + aliases)
        self._resolver = ExpressionResolver(self.index)

    def update(self, **changes):
        self.index = replace(self.index, scenario=replace(self.index.scenario, **changes))

    def capture(self, *args, **kwargs):
        # Publish the current immutable scenario only when a query is requested.
        # Registering every tree node must not rebuild all resolver maps.
        self._resolver = ExpressionResolver(self.index)
        return super().capture(*args, **kwargs)

    def placement_domain(self, frame):
        from .value_binding import number
        coordinate_ids = set(self.coordinates)
        result = []
        for symbol in self.index.symbols:
            if symbol.symbol_id not in coordinate_ids:
                continue
            bounds = frame.engine.ranges.get(symbol.variable)
            if bounds is None:
                continue
            minimum = number(bounds.min, {})
            extent = number(bounds.extent, {})
            if type(minimum) is int and type(extent) is int:
                result.append((symbol.symbol_id, minimum, extent))
        return tuple(sorted(result))

    def selected_child_route(self, branch, child, arm, parent_route):
        edge_prefix = (branch.source.path, arm)
        if self.lineage_parent is None:
            return parent_route + ((*edge_prefix, 0),)
        candidates = [transition for transition in self.lineage_parent.placement_transitions
            if transition.source == child.source and transition.placement_role == 'node'
            and len(transition.current_route) == len(parent_route) + 1
            and transition.current_route[:-1] == parent_route
            and transition.current_route[-1][:2] == edge_prefix]
        bindings = self.coordinate_bindings
        matches = []
        for transition in candidates:
            box = dict((symbol, (minimum, extent))
                       for symbol, minimum, extent in transition.domain_box)
            if all(symbol not in box or box[symbol][0] <= value <
                   box[symbol][0] + box[symbol][1]
                   for symbol, value in bindings.items()):
                matches.append(transition)
        if len(matches) == 1:
            return parent_route + (matches[0].current_route[-1],)
        route = parent_route + ((*edge_prefix, 'unresolved'),)
        self.route_failures[(child.source, route, 'node')] = (
            'workload_lineage_parent_missing' if not matches else
            'workload_lineage_ambiguous')
        return route

    def register(self, occurrence, domain, source, route=(), placement_role='node',
                 transformation=None, domain_box=()):
        expected = (source, domain)
        if occurrence in self.projection and self.projection[occurrence] != expected:
            raise ValueError('scenario occurrence has two source/domain origins')
        self.projection[occurrence] = expected
        known = dict(self.index.scenario.occurrences)
        if occurrence in known:
            if known[occurrence] != domain:
                raise ValueError('scenario occurrence has two execution domains')
        else:
            self.update(occurrences=(*self.index.scenario.occurrences, (occurrence, domain)))
        key = (source, occurrence, placement_role)
        if any((t.source, t.current_occurrence, t.placement_role) == key for t in self.transitions):
            return
        parent_occurrence = parent_route = None
        diagnostics = ()
        relation = 'inactive' if transformation == 'inactive' else 'retained'
        route_failure = self.route_failures.get((source, tuple(route), placement_role))
        if route_failure is not None:
            action = 'unresolved'
            diagnostics = (route_failure,)
            relation = 'unresolved'
        elif self.lineage_parent is None:
            action = transformation or 'initial_selection'
        else:
            candidates = self.parent_transitions.get((source, route, placement_role), ())
            if len(candidates) == 1:
                parent_occurrence = candidates[0].current_occurrence
                parent_route = candidates[0].current_route
                action = transformation or ('retained' if parent_occurrence == occurrence else 'wrapper_remove')
            else:
                action = 'unresolved'
                diagnostics = (('workload_lineage_ambiguous' if candidates else
                                'workload_lineage_parent_missing'),)
                relation = 'unresolved'
        self.transitions.append(PlacementTransition(source, occurrence, tuple(route), placement_role,
            parent_occurrence, parent_route, action, relation, diagnostics,
            tuple(domain_box)))

    def fork_domain(self, parent, occurrence):
        key = 'domain:' + '.'.join(map(str, occurrence))
        self.update(domains=(*self.index.scenario.domains, (key, parent)))
        return key

    def exclude(self, node, occurrence, reason):
        self.exclusions.extend((n.source, occurrence, reason) for n in walk_structure(node))

    def attribution(self, condition):
        result = self._results[condition.query_ref]
        # Selection consumes value provenance. Query logs keep the full access
        # provenance for workload/dependency consumers and for audit.
        coords = result.value_coordinate_ids
        representative = self.representatives.get(condition.query_ref)
        if representative is not None:
            removed = {symbol for symbol, _, _ in representative[0]}
            coords = tuple(c for c in coords if c not in removed)
        return replace(result, coordinate_ids=coords,
                       attribution_complete=result.value_attribution_complete,
                       attribution_reasons=result.value_attribution_reasons)

    def representative_condition(self, node, condition, frame, occurrence):
        """Specialize only an ordinary predicate; never mutate loop context."""
        if frame.ws_scope is not None or any(
                s.path[:len(node.source.path)] == node.source.path for s in self.ws_boundaries):
            return condition
        result = self._results[condition.query_ref]
        if not result.value_attribution_complete:
            return condition
        value = condition.value if condition.value is not None else result.value
        if value is None:
            return condition
        from tilelang import tvm
        bindings, substitutions = [], {}
        logical = []
        for symbol in self.index.symbols:
            if symbol.symbol_id not in result.value_coordinate_ids:
                continue
            coordinate = self.coordinates.get(symbol.symbol_id)
            if coordinate is None or coordinate.kind != 'loop':
                continue
            axes = [a for a in frame.axes
                    if a.execution in ('temporal', 'parallel_element')
                    and a.variable.same_as(symbol.variable)]
            if len(axes) != 1 or axes[0].numeric_minimum is None or axes[0].numeric_extent == 0:
                continue
            minimum = axes[0].numeric_minimum
            if axes[0].execution == 'parallel_element':
                logical.append((symbol, minimum))
                continue
            substitutions[symbol.variable] = tvm.tirx.IntImm(symbol.variable.dtype, minimum)
            bindings.append((symbol.symbol_id, str(symbol.variable), minimum))
        # Temporal first-round policy precedes logical-domain counting. Exact
        # element masks must survive: choosing a representative is a fallback,
        # not permission to enlarge a known access/work domain to the full tile.
        residual = tvm.tirx.stmt_functor.substitute(value, substitutions)
        remaining = set(result.value_coordinate_ids) - {b[0] for b in bindings}
        # Mixed thread/element masks do not yet have an exact separable work
        # contract. Keep their existing representative + thread-domain route.
        logical_only = all(self.coordinates[c].kind == 'loop' for c in remaining)
        if logical and logical_only and condition.value is not None:
            from .dependencies.domains import partition
            domain = _effective(frame)
            if all(partition(domain, predicate).complete
                   for predicate in (residual, tvm.tirx.Not(residual))):
                self.exact_element_conditions.add(condition.query_ref)
                if bindings:
                    self.representatives[condition.query_ref] = (tuple(bindings), str(residual))
                return replace(condition, value=residual)
        if logical:
            from .dependencies.domains import partition
            domain = _effective(frame)
            guard = tvm.tirx.const(True, 'bool')
            for predicate in frame.predicates:
                if predicate.value is None:
                    return condition  # No established legal representative.
                guard = tvm.tirx.And(guard, predicate.value)
            support = partition(domain, guard)
            if not support.complete or not support.domains:
                return condition
            candidates = []
            for part in support.domains:
                point = []
                for symbol, declared_minimum in logical:
                    bounds = part.expression_context.ranges.get(symbol.variable)
                    minimum = bounds.min if bounds is not None else None
                    if minimum is not None and not isinstance(minimum, tvm.tirx.IntImm):
                        return condition
                    point.append(int(minimum) if minimum is not None else declared_minimum)
                candidates.append(tuple(point))
            # Minima belong to one joint box, not unrelated per-axis boxes.
            logical = [(symbol, minimum) for (symbol, _), minimum in zip(logical, min(candidates))]
        for symbol, minimum in logical:
            substitutions[symbol.variable] = tvm.tirx.IntImm(symbol.variable.dtype, minimum)
            bindings.append((symbol.symbol_id, str(symbol.variable), minimum))
        if not substitutions:
            return condition
        residual = tvm.tirx.stmt_functor.substitute(value, substitutions)
        self.representatives[condition.query_ref] = (tuple(bindings), str(residual))
        if condition.value is None:
            # Only attribution is specialized. Opaque data leaves are not
            # a proof of truth, arithmetic safety, or legal memory evaluation.
            return condition
        residual = tvm.arith.Analyzer().simplify(residual)
        return replace(condition, value=residual,
                       status='constant' if isinstance(residual, tvm.tirx.IntImm) else 'symbolic')

    def coordinate_kinds(self, condition):
        return tuple(sorted({self.coordinates[c].kind for c in self.attribution(condition).coordinate_ids}))

    def thread_domain_available(self, condition, axes):
        dependencies = {c for c in self.attribution(condition).coordinate_ids
                        if self.coordinates[c].kind == 'thread'}
        available = {s.symbol_id for s in self.index.symbols if any(
            a.execution == 'thread' and a.numeric_minimum is not None and a.numeric_extent is not None
            and s.variable.same_as(a.variable) for a in axes)}
        return dependencies <= available

    def select(self, node, condition, frame, occurrence):
        use = self._uses[node.source, 'condition']
        result = self.attribution(condition)
        kinds = self.coordinate_kinds(condition)
        if condition.integer_value is not None:
            arm, basis = ('then' if condition.integer_value else 'else'), 'resolved'
        elif kinds:
            arm, basis = 'preserve_domain', 'thread_domain' if kinds == ('thread',) else 'execution_domain'
        elif not result.attribution_complete:
            arm, basis = 'preserve_domain', 'incomplete_attribution'
        else:
            arm, basis = 'then', 'assumed_first'
        self.update(choices=(*self.index.scenario.choices, (node.source, frame.scenario_domain, arm)))
        self.selections.append(BranchSelection(node.source, occurrence, frame.scenario_domain,
            use.use_id, str(use.expression), arm, basis, result.coordinate_ids,
            result.attribution_complete, result.attribution_reasons,
            *self.representatives.get(condition.query_ref, ((), None))))
        if arm != 'preserve_domain':
            for role, child in node.children:
                if role != arm:
                    self.exclude(child, occurrence, 'unselected_' + role)
        return arm

    def preserve(self, node, frame):
        """WS joins are intentionally unselected, not missing scenario data."""
        self.update(choices=(*self.index.scenario.choices,
                             (node.source, frame.scenario_domain, 'preserve_domain')))
        return 'preserve_domain'

    def condition_node(self, node, frame, occurrence, snapshot):
        from tilelang import tvm
        route = frame.domain_route + ((node.source.path, 'condition', 0),)
        self.register(occurrence, frame.scenario_domain, node.source, route,
                      placement_role='condition', domain_box=self.placement_domain(frame))
        use = self._uses[node.source, 'condition']
        syntax = StatementNode('evaluate', node.source, tvm.tirx.Evaluate(use.expression),
                               (('value', use.expression), ('selection_condition_use', use.use_id)))
        return ContextNode('evaluate', node.source, occurrence, snapshot, syntax=syntax)


def _route_ref(route):
    import json
    return 'domain-route:' + json.dumps(route, separators=(',', ':'), ensure_ascii=True)


def _operation_projections(product, parent, transitions):
    from .value_binding import operation_identity
    by_current = {(t.source, t.current_occurrence): t for t in transitions
                  if t.placement_role in ('node', 'condition')}
    parent_sites = {(s.source, s.occurrence, s.use_id, s.expression_path): s
                    for s in getattr(parent, 'operation_sites', ())}
    parent_projection = {p.current_operation_id: p
                         for p in getattr(parent, 'operation_projections', ())}
    result = []
    for site in product.operation_sites:
        current = operation_identity(site)
        transition = by_current.get((site.source, site.occurrence))
        if transition is None:
            result.append(OperationProjection(current, None, None, current, None,
                _route_ref(()), None, 'unresolved', 'unresolved', 'unresolved',
                diagnostics=('workload_lineage_transition_missing',)))
            continue
        route_ref = _route_ref(transition.current_route)
        if parent is None:
            result.append(OperationProjection(current, None, current, current, None,
                route_ref, None, transition.transformation, transition.domain_relation,
                'owner', lineage=(OperationLineageStep(transition.transformation, None, current),),
                diagnostics=transition.diagnostics))
            continue
        key = (site.source, transition.parent_occurrence, site.use_id, site.expression_path)
        parent_site = parent_sites.get(key)
        previous = operation_identity(parent_site) if parent_site is not None else None
        inherited = parent_projection.get(previous)
        diagnostics = list(transition.diagnostics)
        if parent_site is None:
            diagnostics.append('workload_lineage_operation_anchor_mismatch')
        elif inherited is None:
            diagnostics.append('workload_lineage_parent_projection_missing')
        workload_ref = inherited.workload_ref if inherited is not None else None
        lineage = ((*inherited.lineage, OperationLineageStep(
            transition.transformation, previous, current)) if inherited is not None else ())
        result.append(OperationProjection(current, previous, workload_ref, current, previous,
            route_ref, _route_ref(transition.parent_route or ()), transition.transformation,
            transition.domain_relation if not diagnostics else 'unresolved',
            inherited.charging_relation if inherited is not None else 'unresolved',
            inherited.charge_ref if inherited is not None else None, lineage,
            tuple(dict.fromkeys(diagnostics))))
    return tuple(result)


def select_branches(structure, *, policy='first', coordinate_bindings=()):
    if policy != 'first':
        raise ValueError('only explicit first-arm scenario selection is supported')
    lineage_parent = structure if isinstance(structure, SelectedStructureResult) else None
    base = structure.original if lineage_parent is not None else structure
    if base.queries is None:
        raise ValueError('branch selection requires the structure query inventory')
    session = SelectionQueries(base, lineage_parent)
    context = restore_expressions(base.normalized_root.context.expressions)
    coordinates = {c.symbol_id: c for c in session.index.coordinates}
    symbols = {s.symbol_id: s for s in session.index.symbols}
    if len(dict(coordinate_bindings)) != len(coordinate_bindings):
        raise ValueError('duplicate representative coordinate binding')
    session.coordinate_bindings = dict(coordinate_bindings)
    for symbol_id, value in coordinate_bindings:
        coordinate = coordinates.get(symbol_id)
        if coordinate is None or coordinate.kind != 'cta' or type(value) is not int:
            raise ValueError('representative bindings require CTA symbol IDs and integer values')
        from tilelang import tvm
        variable = symbols[symbol_id].variable
        context.fixed_coordinates[variable] = tvm.tirx.IntImm(variable.dtype, value)
    root = normalize_context(base.traversal_root or base.raw_root, context, queries=session)
    product = assemble_structure(base.raw_root, root, session.finish(),
                                 excluded_sources=(s for s, _, _ in session.exclusions), ws_origin=base,
                                 compiler_layout_facts=base.compiler_layout_facts)
    represented = {(n.source, n.occurrence) for n in walk_structure(root)}
    missing = tuple(StructureIssue(s, 'selected_occurrence_missing', 'unknown_context', o)
                    for o, (s, _) in session.projection.items() if (s, o) not in represented)
    product = replace(product, issues=(*product.issues, *missing))
    product = replace(product, traversal_root=base.traversal_root, topology_records=base.topology_records)
    result = SelectedStructureResult(**{f.name: getattr(product, f.name) for f in fields(StructureResult)},
                                   original=base, selections=tuple(session.selections), policy=policy,
                                   exclusions=tuple(session.exclusions),
                                   coordinate_bindings=tuple(coordinate_bindings),
                                   normalization_projection=tuple((s, o, d) for o, (s, d) in session.projection.items()),
                                   placement_transitions=tuple(session.transitions))
    return replace(result, operation_projections=_operation_projections(
        result, lineage_parent, result.placement_transitions))


def branch_selection_report(result):
    from collections import Counter
    from ..progress import fact
    if not isinstance(result, SelectedStructureResult):
        raise TypeError('selection report requires SelectedStructureResult')
    report = structure_report(result)
    counts = Counter(s.basis for s in result.selections)
    report.update(schema_version=4, policy=result.policy, scenario='selected_execution_path',
        ws_policy='preserve_conditions_and_ownership_refresh_outer_context',
        original_structure_summary=structure_report(result.original)['summary'],
        selections=[dict(source=s.source.node_id, occurrence=list(s.occurrence), domain=s.domain,
                         condition_use=s.condition_use, condition=s.condition, arm=s.arm, basis=s.basis,
                         coordinate_ids=list(s.coordinate_ids), attribution_complete=s.attribution_complete,
                         attribution_reasons=list(s.attribution_reasons),
                         representative_bindings=list(s.representative_bindings),
                         representative_condition=s.representative_condition)
                    for s in result.selections])
    nodes = tuple(walk_structure(result.normalized_root))
    ws_paths = tuple(n.occurrence for n in nodes if n.ws is not None)
    in_ws = lambda path: any(path[:len(p)] == p for p in ws_paths)
    ordinary = tuple(n for n in nodes if not in_ws(n.occurrence))
    report['summary'].update(stage='selection', selection_count=len(result.selections),
                             choices=dict(counts), ordinary_branches_remaining=sum(
                                 n.kind == 'branch' for n in ordinary),
                             preserved_ws_scope_count=len(ws_paths))
    # Overall coverage intentionally retains all findings. A thread membership
    # query or a loop-bound gap is not a failure to select a control-flow arm.
    structural_gaps = [i for i in result.issues if not in_ws(i.occurrence) and (i.reason == 'selected_occurrence_missing'
                       or i.reason.startswith('structure_not_interpreted:')
                       or i.reason == 'enclosing_structure_unknown')]
    participation_issues = [i for i in report['summary']['issues'] if i['category'] == 'thread_participation']
    context_issues = [i for i in report['summary']['issues'] if i['category'] != 'thread_participation']
    report['summary'].update(
        control_selection_status='limited' if structural_gaps or result.missing_sources or
            any(n.kind == 'branch' or n.branch is not None for n in ordinary) else 'complete',
        participation_status='limited' if participation_issues else 'complete',
        context_status='limited' if context_issues or result.retained_sources else 'complete',
        control_choice_count=sum(s.arm != 'preserve_domain' for s in result.selections),
        participant_group_count=sum(n.participation is not None for n in nodes),
        execution_condition_group_count=sum(n.execution_condition is not None for n in nodes),
        attribution_status='limited' if any(not s.attribution_complete and s.basis != 'resolved'
                                          for s in result.selections) else 'complete')
    report['participation_issues'] = participation_issues
    report['context_issues'] = context_issues
    report['notice'] = ('Only established coordinate-independent ordinary branches use the first arm. '
                        'Coordinates used only to address unknown tensor data do not select an execution domain; '
                        'such numerical conditions assume the first arm without evaluating tensor values. '
                        'Outside WS, known temporal coordinates select the first iteration. Exact logical '
                        'element partitions are preserved before falling back to logical-coordinate minima. '
                        'Only predicates are specialized. This representative-path approximation '
                        'does not prove the original predicate over the full domain; representative '
                        'bindings are recorded per choice, including resolved choices. '
                        'Addresses and loop domains stay symbolic. Residual CTA/mixed or incompletely '
                        'attributed conditions retain guarded alternatives. '
                        'This is a selected scenario, '
                        'not a worst-case estimate. WS scopes preserve all internal conditions and inactive '
                        'structure for WS preparation; they are not unfinished ordinary selections. '
                        'Thread domains remain participation constraints. Overall coverage includes unresolved '
                        'participation and context; control selection is reported separately.')
    report['query_scenario'] = dict(
        coordinate_bindings=[dict(symbol_id=s, value=v) for s, v in result.coordinate_bindings],
        domains=[dict(domain=d, parent=p) for d, p in result.queries.index.scenario.domains],
        occurrences=[dict(occurrence=list(o), domain=d) for o, d in result.queries.index.scenario.occurrences])
    report['identity_policy'] = ('Source/use/reference IDs are shared with the original artifact. '
                                 'Context occurrences belong to this newly normalized scenario.')
    original_nodes = tuple(walk_structure(result.original.normalized_root))
    report['source_projection'] = [dict(source=n.source.node_id, selected_occurrence=list(n.occurrence),
        original_occurrences=[list(o.occurrence) for o in original_nodes if o.source == n.source])
        for n in walk_structure(result.normalized_root)]
    report['normalization_projection'] = [dict(source=s.node_id, selected_occurrence=list(o), domain=d)
                                          for s, o, d in result.normalization_projection]
    report['placement_transitions'] = [dict(source=t.source.node_id,
        current_occurrence=list(t.current_occurrence), current_route=t.current_route,
        placement_role=t.placement_role,
        parent_occurrence=None if t.parent_occurrence is None else list(t.parent_occurrence),
        parent_route=t.parent_route, transformation=t.transformation,
        domain_relation=t.domain_relation, diagnostics=list(t.diagnostics),
        domain_box=[dict(symbol_id=s, minimum=m, extent=e)
                    for s, m, e in t.domain_box])
        for t in result.placement_transitions]
    report['operation_projections'] = [dict(current_operation_id=p.current_operation_id,
        parent_operation_id=p.parent_operation_id, workload_ref=p.workload_ref,
        current_placement=p.current_placement, parent_placement=p.parent_placement,
        current_domain_ref=p.current_domain_ref, parent_domain_ref=p.parent_domain_ref,
        transformation=p.transformation, domain_relation=p.domain_relation,
        charging_relation=p.charging_relation, charge_ref=p.charge_ref,
        diagnostics=list(p.diagnostics), lineage=[dict(transformation=s.transformation,
            input_placement=s.input_placement, output_placement=s.output_placement)
            for s in p.lineage]) for p in result.operation_projections]
    selected_sources = {n.source for n in walk_structure(result.normalized_root)}
    report['excluded_sources'] = sorted({s.node_id for s, _, _ in result.exclusions
                                         if s not in selected_sources})
    report['exclusions'] = [dict(source=s.node_id, selection_occurrence=list(o), reason=r)
                            for s, o, r in result.exclusions]
    return fact(report)
