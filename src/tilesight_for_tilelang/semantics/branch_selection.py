"""Choose an explicit structural scenario; never evaluate tensor computation.

The original definition inventory is shared, not rebuilt from pruned syntax.
Only structural joins acquire an occurrence-domain-specific choice. Numerical
selects, conditional stores and effect definitions keep their original meaning.
"""
from dataclasses import fields, replace

from .contracts import (BranchSelection, ContextNode, QueryScenario,
                        SelectedStructureResult, StatementNode, StructureResult, StructureIssue)
from .context_traversal import normalize_context
from .expression_query import ExpressionResolver
from .scoped_context import restore_expressions
from .structure_pass import assemble_structure, structure_report, walk_structure
from .structure_queries import StructureQuerySession


class SelectionQueries(StructureQuerySession):
    def __init__(self, structure):
        # Reuse stable source, symbol, use and reference IDs from structure.
        self.index = replace(structure.queries.index, scenario=QueryScenario())
        self.root_uses = structure.queries.root_uses
        self._roots = frozenset(self.root_uses)
        self._uses = {(u.source, u.operand): u for u in self.index.uses}
        self._results = {}
        self.selections = []
        self.exclusions = []
        self.projection = {}
        self.coordinates = {c.symbol_id: c for c in self.index.coordinates}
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

    def register(self, occurrence, domain, source):
        expected = (source, domain)
        if occurrence in self.projection and self.projection[occurrence] != expected:
            raise ValueError('scenario occurrence has two source/domain origins')
        self.projection[occurrence] = expected
        known = dict(self.index.scenario.occurrences)
        if occurrence in known:
            if known[occurrence] != domain:
                raise ValueError('scenario occurrence has two execution domains')
            return
        self.update(occurrences=(*self.index.scenario.occurrences, (occurrence, domain)))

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
        return replace(result, coordinate_ids=result.value_coordinate_ids,
                       attribution_complete=result.value_attribution_complete,
                       attribution_reasons=result.value_attribution_reasons)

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
            result.attribution_complete, result.attribution_reasons))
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
        self.register(occurrence, frame.scenario_domain, node.source)
        use = self._uses[node.source, 'condition']
        syntax = StatementNode('evaluate', node.source, tvm.tirx.Evaluate(use.expression),
                               (('value', use.expression), ('selection_condition_use', use.use_id)))
        return ContextNode('evaluate', node.source, occurrence, snapshot, syntax=syntax)


def select_branches(structure, *, policy='first', coordinate_bindings=()):
    if policy != 'first':
        raise ValueError('only explicit first-arm scenario selection is supported')
    if isinstance(structure, SelectedStructureResult):
        raise ValueError('branch selection requires the original StructureResult')
    if structure.queries is None:
        raise ValueError('branch selection requires the structure query inventory')
    session = SelectionQueries(structure)
    context = restore_expressions(structure.normalized_root.context.expressions)
    coordinates = {c.symbol_id: c for c in session.index.coordinates}
    symbols = {s.symbol_id: s for s in session.index.symbols}
    if len(dict(coordinate_bindings)) != len(coordinate_bindings):
        raise ValueError('duplicate representative coordinate binding')
    for symbol_id, value in coordinate_bindings:
        coordinate = coordinates.get(symbol_id)
        if coordinate is None or coordinate.kind != 'cta' or type(value) is not int:
            raise ValueError('representative bindings require CTA symbol IDs and integer values')
        from tilelang import tvm
        variable = symbols[symbol_id].variable
        context.fixed_coordinates[variable] = tvm.tirx.IntImm(variable.dtype, value)
    root = normalize_context(structure.raw_root, context, queries=session)
    product = assemble_structure(structure.raw_root, root, session.finish(),
                                 excluded_sources=(s for s, _, _ in session.exclusions), ws_origin=structure,
                                 compiler_layout_facts=structure.compiler_layout_facts)
    represented = {(n.source, n.occurrence) for n in walk_structure(root)}
    missing = tuple(StructureIssue(s, 'selected_occurrence_missing', 'unknown_context', o)
                    for o, (s, _) in session.projection.items() if (s, o) not in represented)
    product = replace(product, issues=(*product.issues, *missing))
    return SelectedStructureResult(**{f.name: getattr(product, f.name) for f in fields(StructureResult)},
                                   original=structure, selections=tuple(session.selections), policy=policy,
                                   exclusions=tuple(session.exclusions),
                                   coordinate_bindings=tuple(coordinate_bindings),
                                   normalization_projection=tuple((s, o, d) for o, (s, d) in session.projection.items()))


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
                         attribution_reasons=list(s.attribution_reasons))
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
                        'Loop/CTA/mixed or incompletely attributed conditions retain guarded alternatives. '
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
    selected_sources = {n.source for n in walk_structure(result.normalized_root)}
    report['excluded_sources'] = sorted({s.node_id for s, _, _ in result.exclusions
                                         if s not in selected_sources})
    report['exclusions'] = [dict(source=s.node_id, selection_occurrence=list(o), reason=r)
                            for s, o, r in result.exclusions]
    return fact(report)
