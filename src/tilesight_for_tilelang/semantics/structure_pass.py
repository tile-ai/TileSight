"""Standalone P0 boundary using the shared recursive/context implementation.

No semantic Walker, operation materialization, dependency solver or TileSight
Builder is involved. Callers supply an ExpressionContext when bindings exist.
"""

from .contracts import StructureIssue, StructureResult, ThreadPartitionFact
from .structure import WS_SCOPE_ATTRIBUTE, extract_structure


def walk_structure(root):
    """Ordered occurrences; source IDs may repeat after domain partitioning."""
    yield root
    for _, child in root.children:
        yield from walk_structure(child)


def _partition(node, ws_scope, occurrence):
    from tilelang import tvm
    from .dependencies.domains import resolve
    from .dependencies.regions import _same
    from ..errors import Refusal

    roles = tuple((role, child.source) for role, child in node.children)
    if node.interpretation_status not in ('interpreted', 'empty'):
        return ThreadPartitionFact(node.source, 'unresolved', ws_scope, roles, occurrence)
    try:
        predicate, reason = resolve(node.syntax.attribute('condition'), node.domain)
    except Refusal:
        return ThreadPartitionFact(node.source, 'unresolved', ws_scope, roles, occurrence)
    if reason:
        return ThreadPartitionFact(node.source, 'unresolved', ws_scope, roles, occurrence)
    variables = []
    if isinstance(predicate, tvm.tirx.PrimExpr):
        tvm.tirx.stmt_functor.post_order_visit(predicate,
            lambda x: variables.append(x) if isinstance(x, tvm.tirx.Var) else None)
    threads = tuple(a.variable for a in node.domain.axes if a.execution == 'thread')
    status = ('thread_partition' if any(_same(v, t) for v in variables for t in threads)
              else 'uniform')
    return ThreadPartitionFact(node.source, status, ws_scope, roles, occurrence)


def normalize_structure(tree, context=None):
    """Preserve source syntax and normalize only available structural context.

    Symbolic loop bounds remain in syntax; unavailable effective domains are
    explicit limitations, not fabricated counts. This pass does not assert
    operation semantics completeness, even if structural coverage is complete.
    """
    from .dependencies.recursive import interpret, root_domain

    root = interpret(tree, domain=root_domain(context), structure_only=True)
    issues, partitions, retained = [], [], []

    def visit(node, ws_scope=None, occurrence=()):
        syntax = node.syntax
        if syntax is not None and syntax.kind == 'attribute' and syntax.attribute('attr_key') == WS_SCOPE_ATTRIBUTE:
            ws_scope = syntax.source
        for gap in node.gaps:
            # These are preserved annotations, not failed structure parsing.
            if not gap.startswith('block_effect_deferred:'):
                issues.append(StructureIssue(node.source, gap, node.interpretation_status, occurrence))
        if node.interpretation_status == 'retained':
            retained.append(node.source)
        if node.kind == 'branch':
            partitions.append(_partition(node, ws_scope, occurrence))
        for index, (_, child) in enumerate(node.children):
            visit(child, ws_scope, occurrence + (index,))

    visit(root)
    represented = {node.source for node in walk_structure(root)}
    missing = tuple(node.source for node in walk_structure(tree) if node.source not in represented)
    return StructureResult(tree, root, tuple(partitions), tuple(issues),
                           tuple(dict.fromkeys(retained)), missing)


def analyze_structure(statement, context=None):
    """P0a + P0b only; accepts a captured statement, not a compiled kernel."""
    return normalize_structure(extract_structure(statement), context)


def structure_summary(result):
    """Small JSON-safe stage summary; no source interpretation during rendering."""
    from collections import Counter

    syntax = tuple(walk_structure(result.raw_root))
    normalized = tuple(walk_structure(result.normalized_root))
    marked = any(n.kind == 'attribute' and n.attribute('attr_key') == WS_SCOPE_ATTRIBUTE for n in syntax)
    partitioned = any(p.status == 'thread_partition' for p in result.partitions)
    # A thread partition alone can be reduction, not necessarily WS.
    confirmed = any(p.status == 'thread_partition' and p.compiler_ws_scope is not None
                    for p in result.partitions)
    ws = ('identified' if confirmed else
          'unresolved' if marked or partitioned or result.coverage_status != 'complete' else 'absent')
    return {
        'stage': 'structure', 'execution_status': 'completed',
        'coverage_status': result.coverage_status,
        'source_nodes': len(syntax), 'normalized_occurrences': len(normalized),
        'node_kinds': dict(sorted(Counter(n.kind for n in syntax).items())),
        'ws_classification': ws,
        'partitions': [dict(source=p.source.node_id, occurrence=list(p.occurrence), status=p.status,
                            compiler_ws_scope=None if p.compiler_ws_scope is None else p.compiler_ws_scope.node_id,
                            roles=[dict(role=role, source=source.node_id) for role, source in p.roles])
                       for p in result.partitions],
        'issues': [dict(source=i.source.node_id, occurrence=list(i.occurrence),
                        reason=i.reason, status=i.status) for i in result.issues],
        'retained_sources': [s.node_id for s in result.retained_sources],
        'missing_sources': [s.node_id for s in result.missing_sources],
        'workload': 'not_analyzed', 'dependencies': 'not_analyzed',
    }


def syntax_report(node):
    """Serialize P0a even when later context normalization cannot finish."""
    return dict(source=node.source.node_id, kind=node.kind,
                statement_type=type(node.statement).__name__,
                attributes={key: str(value) for key, value in node.attributes},
                children=[dict(role=role, node=syntax_report(child)) for role, child in node.children])


def structure_report(result):
    """Serialize the preserved trees; no expression solving or target imports."""
    def normalized(node, path=()):
        ctx = node.domain.expression_context
        unresolved = any(not gap.startswith('block_effect_deferred:')
                         for gap in node.gaps + node.domain.gaps)
        status = ('unknown_context' if node.interpretation_status == 'retained' else
                  'inactive' if node.interpretation_status == 'empty' else
                  'limited' if unresolved or node.interpretation_status == 'reached_unresolved' else
                  'resolved' if node.interpretation_status == 'interpreted' else 'unknown')
        return dict(
            occurrence=list(path), source=node.source.node_id, kind=node.kind,
            context_status=status,
            empty=node.domain.empty,
            axes=[dict(source=a.source.node_id, variable=str(a.variable), start=str(a.start),
                       extent=str(a.extent), execution=a.execution, physical_tag=a.physical_tag)
                  for a in node.domain.axes],
            ranges=[dict(variable=str(var), start=str(bounds.min), extent=str(bounds.extent))
                    for var, bounds in ctx.ranges.items()],
            predicates=[str(p) for p in node.domain.predicates],
            gaps=list(node.gaps),
            children=[dict(role=role, node=normalized(child, path + (index,)))
                      for index, (role, child) in enumerate(node.children)],
        )

    return dict(schema_version=1, summary=structure_summary(result),
                raw_tree=syntax_report(result.raw_root), normalized_tree=normalized(result.normalized_root))
