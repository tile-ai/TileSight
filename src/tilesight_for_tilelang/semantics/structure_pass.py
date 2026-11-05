"""Public structure stage: immutable contextual facts, no semantic callbacks."""
from dataclasses import replace

from .contracts import StructureIssue, StructureResult, ThreadPartitionFact
from .context_traversal import normalize_context, classify_ws_structure
from .scoped_context import scoped_expression_report, loop_domain_report
from .structure import WS_SCOPE_ATTRIBUTE, extract_structure
from .issuers import bind_issuers, context_reference, issuer_report
from .structure_queries import StructureQuerySession, structure_query_report
from ..progress import fact
from .access_descriptions import describe_operations, access_inventory_report

STRUCTURE_SCHEMA_VERSION = 11


def walk_structure(root):
    """Ordered occurrences; a source can appear in several contextual domains."""
    yield root
    for _, child in root.children:
        yield from walk_structure(child)


def normalize_structure(tree, context=None, *, compiler_layout_facts=()):
    queries = StructureQuerySession(tree)
    root = normalize_context(tree, context, queries=queries)
    baseline = assemble_structure(tree, root, queries.finish(), compiler_layout_facts=compiler_layout_facts)
    anchors = tuple(n for n in walk_structure(baseline.normalized_root) if n.ws is not None)
    if anchors:
        # Discover with ordinary rules, then refine only recognized regions.
        scoped = StructureQuerySession(tree, index=queries.index, ws_anchors=anchors)
        root = normalize_context(tree, context, queries=scoped)
        baseline = assemble_structure(tree, root, scoped.finish(), ws_origin=baseline,
                                      compiler_layout_facts=compiler_layout_facts)
    from .structure_topology import participant_loops
    traversal, records = participant_loops(baseline)
    if not records:
        return baseline
    replay = StructureQuerySession(tree, index=queries.index, ws_anchors=anchors)
    root = normalize_context(traversal, context, queries=replay)
    product = assemble_structure(tree, root, replay.finish(), ws_origin=baseline,
                                 compiler_layout_facts=compiler_layout_facts)
    return replace(product, traversal_root=traversal, topology_records=records)


def assemble_structure(tree, root, query_log, *, excluded_sources=(), ws_origin=None, compiler_layout_facts=()):
    """Rebuild inventories from one contextual tree and its own query view."""
    from .participant_domains import capture_participants
    root = capture_participants(root)
    from .ws_structure import annotate_ws
    issuers = bind_issuers(root)
    operations = describe_operations(root, query_log.index)
    if ws_origin is None:
        root = annotate_ws(root, operations, issuers)
    else:
        from .ws_structure.rebinding import rebind_ws
        root = rebind_ws(root, operations, issuers, ws_origin)
    issues, partitions, retained = [], [], []

    def visit(node, ws_scope=None):
        syntax = node.syntax
        if node.ws is not None:
            ws_scope = node.source
            issues.extend(StructureIssue(node.source, reason, node.status, node.occurrence, 'ws_structure')
                          for reason in node.ws.issues)
        if syntax is not None and syntax.kind == 'attribute' and syntax.attribute('attr_key') == WS_SCOPE_ATTRIBUTE:
            ws_scope = syntax.source
        for reason in dict.fromkeys(node.diagnostics + node.context.diagnostics):
            issues.append(StructureIssue(node.source, reason, node.status, node.occurrence))
        if node.status == 'unknown_context':
            retained.append(node.source)
        if node.execution_condition is not None:
            issues.extend(StructureIssue(node.source, reason, node.status, node.occurrence,
                          'condition_attribution') for reason in node.execution_condition.diagnostics)
        if node.kind in ('branch', 'domain_group'):
            classification = node.domain_fact.classification if node.domain_fact is not None else 'unresolved'
            status = 'thread_partition' if classification == 'participant_partition' else classification
            partitions.append(ThreadPartitionFact(node.source, status, ws_scope,
                tuple((role, child.source) for role, child in node.children), node.occurrence))
            if node.participation is not None:
                reasons = list(node.participation.diagnostics)
                if classification not in ('uniform', 'participant_partition'):
                    reasons.append('participant_domain_unresolved')
                issues.extend(StructureIssue(node.source, reason, node.status, node.occurrence,
                                              'thread_participation') for reason in dict.fromkeys(reasons))
            elif classification == 'unresolved' and node.status == 'interpreted':
                issues.append(StructureIssue(node.source, 'branch_participation_unresolved', node.status, node.occurrence))
        for _, child in node.children:
            visit(child, ws_scope)

    visit(root)
    represented = {node.source for node in walk_structure(root)}
    excluded = set(excluded_sources)
    missing = tuple(node.source for node in walk_structure(tree)
                    if node.source not in represented and node.source not in excluded)
    return StructureResult(tree, root, tuple(partitions), tuple(issues),
                           tuple(dict.fromkeys(retained)), missing, classify_ws_structure(root), issuers, query_log,
                           operations, compiler_layout_facts)


def analyze_structure(statement, context=None):
    return normalize_structure(extract_structure(statement), context)


def structure_summary(result):
    """Pure stage summary. WS classification does not depend on other gaps."""
    from collections import Counter
    syntax = tuple(walk_structure(result.raw_root))
    normalized = tuple(walk_structure(result.normalized_root))
    marked = bool(result.ws_groups)
    ws_nodes = tuple(n for n in normalized if n.ws is not None)
    confirmed = any(n.ws.roles for n in ws_nodes)
    return {
        'stage': 'structure', 'execution_status': 'completed',
        'coverage_status': result.coverage_status,
        'source_nodes': len(syntax), 'normalized_occurrences': len(normalized),
        'operation_site_count': len(result.operation_sites),
        'ws_scope_count': len(ws_nodes),
        'node_kinds': dict(sorted(Counter(n.kind for n in syntax).items())),
        'ws_classification': 'identified' if confirmed else 'unresolved' if marked else 'absent',
        'partitions': [dict(source=p.source.node_id, occurrence=list(p.occurrence), status=p.status,
                            compiler_ws_scope=None if p.compiler_ws_scope is None else p.compiler_ws_scope.node_id,
                            roles=[dict(role=role, source=source.node_id) for role, source in p.roles])
                       for p in result.partitions],
        'issues': [dict(source=i.source.node_id, occurrence=list(i.occurrence), reason=i.reason, status=i.status,
                        category=i.category)
                   for i in result.issues],
        'retained_sources': [s.node_id for s in result.retained_sources],
        'missing_sources': [s.node_id for s in result.missing_sources],
        'issuers': (dict(scope_count=len(result.issuers.scopes),
                         binding_count=len(result.issuers.bindings),
                         statuses=dict(sorted(Counter(b.status for b in result.issuers.bindings).items())))
                    if result.issuers is not None else {'execution_status': 'not_analyzed'}),
        'workload': 'not_analyzed', 'dependencies': 'not_analyzed',
        'expression_queries': (dict(policy='structure-position-query-v2',
            roots=len(result.queries.root_uses), executed=len(result.queries.results),
            statuses=dict(sorted(Counter(q.status for q in result.queries.results).items())))
            if result.queries else None),
    }


def syntax_report(node):
    return fact(dict(source=node.source.node_id, kind=node.kind, statement_type=type(node.statement).__name__,
                attributes={key: str(value) for key, value in node.attributes},
                children=[dict(role=role, node=syntax_report(child)) for role, child in node.children]))


def structure_report(result):
    """Project recorded identities/expressions. Never reconstruct an analyzer."""
    from .participant_domains import participant_report
    from .ws_structure import ws_report
    from ..capture_layouts import layout_fact_report
    nodes = tuple(walk_structure(result.normalized_root))
    def reference(node):
        return context_reference(node.occurrence)
    axes = {id(node.loop): reference(node) for node in nodes if node.loop is not None}
    issuers = {b.occurrence: b for b in result.issuers.bindings} if result.issuers is not None else {}
    use_refs = {}
    if result.queries:
        for use in result.queries.index.uses:
            use_refs.setdefault(use.source, []).append(use.use_id)

    def normalized(node):
        ctx = node.context
        tables = dict(ctx.expressions.tables)
        axis_refs = {axis.variable: axes[id(axis)] for axis in ctx.axes}
        expression = lambda item: scoped_expression_report(item)
        return dict(
            context_ref=reference(node), occurrence=list(node.occurrence), source=node.source.node_id, kind=node.kind,
            semantic_kind='ws_scope' if node.ws is not None else node.kind,
            ws_ref=node.ws.scope_id if node.ws is not None else None,
            expression_uses=use_refs.get(node.source, []),
            issuer_ref=issuers[node.occurrence].issuer_ref if node.occurrence in issuers else None,
            issuer_status=issuers[node.occurrence].status if node.occurrence in issuers else 'not_analyzed',
            participants=participant_report(ctx.participants) if ctx.participants is not None else None,
            declared_participants=participant_report(node.declaration_participants)
                                  if node.declaration_participants is not None else None,
            context_status=(node.status if node.status != 'interpreted' else
                            'limited' if node.diagnostics or ctx.diagnostics else 'resolved'),
            empty=ctx.empty,
            activation_status=('inactive' if ctx.empty else 'unresolved' if any(p.value is None for p in ctx.predicates)
                               else 'symbolic' if any(p.integer_value is None for p in ctx.predicates) else 'known'),
            ws_scope=None if ctx.ws_scope is None else ctx.ws_scope.node_id,
            axes=[dict(axis_ref=axes[id(a)], **loop_domain_report(a)) for a in ctx.axes],
            ranges=[dict(axis_ref=axis_refs.get(var), variable=str(var), start=str(bounds.min), extent=str(bounds.extent))
                    for var, bounds in tables.get('ranges', ())],
            predicates=[dict(context_ref=reference(node), axis_refs=list(axis_refs.values()), **expression(p))
                        for p in ctx.predicates],
            loop=None if node.loop is None else dict(axis_ref=axes[id(node.loop)], **loop_domain_report(node.loop)),
            branch=None if node.branch is None else dict(classification=node.branch.classification,
                                                        condition=expression(node.branch.condition)),
            participation=None if node.participation is None else dict(
                classification=node.participation.classification,
                condition=expression(node.participation.condition),
                gaps=list(node.participation.diagnostics),
                meaning='Child predicates constrain participating threads; children are not control-path choices.'),
            execution_condition=None if node.execution_condition is None else dict(
                condition=expression(node.execution_condition.condition),
                coordinate_ids=list(node.execution_condition.coordinate_ids),
                coordinate_kinds=list(node.execution_condition.coordinate_kinds),
                attribution_complete=node.execution_condition.attribution_complete,
                gaps=list(node.execution_condition.diagnostics),
                meaning='Guarded alternatives; not sequential children. Coordinates remain symbolic.'),
            binding=None if node.binding is None else expression(node.binding),
            gaps=list(dict.fromkeys(node.diagnostics + ctx.diagnostics)),
            children=[dict(role=role, node=normalized(child)) for role, child in node.children],
        )

    return fact(dict(schema_version=STRUCTURE_SCHEMA_VERSION, summary=structure_summary(result),
                topology_transformations=result.topology_records,
                operation_sites=access_inventory_report(result.operation_sites),
                raw_tree=syntax_report(result.raw_root), normalized_tree=normalized(result.normalized_root),
                issuers=None if result.issuers is None else issuer_report(result.issuers),
                expression_queries=None if result.queries is None else structure_query_report(result.queries),
                compiler_layout_facts=layout_fact_report(result.compiler_layout_facts),
                ws_scopes=[ws_report(n.ws) for n in nodes if n.ws is not None],
                ws_groups=[dict(marker=g.marker.node_id, marker_occurrence=list(g.marker_occurrence),
                    partitions=[reference(n) for n in g.partitions], common=[reference(n) for n in g.common])
                    for g in result.ws_groups]))
