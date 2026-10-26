"""P1: preserve source ownership while identifying target execution scopes.

No branch truth evaluation, workload aggregation, dependency inference or WS
conversion takes place here. Unsupported transformations stay local and visible.
"""
import json
from dataclasses import replace
from uuid import uuid4

from ..contracts import SelectedStructureResult
from ..structure import WS_SCOPE_ATTRIBUTE
from .contracts import ExecutionNode, ExecutionStructure, PlannedOperation, PlanDiagnostic


def _walk(node):
    yield node
    for _, child in node.children:
        yield from _walk(child)


def _node_id(node):
    return 'execution:' + '.'.join(map(str, node.occurrence))


def _operation_id(site):
    return 'operation:' + json.dumps([site.source.path, site.occurrence, site.expression_path],
                                     separators=(',', ':'), ensure_ascii=True)


def normalize_execution_structure(selected):
    if not isinstance(selected, SelectedStructureResult):
        raise TypeError('execution structure requires SelectedStructureResult')
    nodes = tuple(_walk(selected.normalized_root))
    by_key = {(n.source.path, n.occurrence): n for n in nodes}
    if len(by_key) != len(nodes):
        raise ValueError('duplicate source occurrence')
    bindings = {(b.source.path, b.occurrence): b for b in selected.issuers.bindings} if selected.issuers else {}
    sites = {}
    for site in selected.operation_sites:
        key = (site.source.path, site.occurrence)
        if key not in by_key:
            raise ValueError('operation has no selected contextual occurrence')
        sites.setdefault(key, []).append(site)
    marked = {g.marker_occurrence for g in selected.ws_groups}
    owners, mappings, diagnostics = {}, [], []

    def issue(node, code, explanation):
        diagnostics.append(PlanDiagnostic(code, _node_id(node), node.source.node_id, explanation))

    def claim(node, owner, disposition):
        mappings.append((node.source.node_id, node.occurrence, owner, disposition))
        result = []
        for site in sites.get((node.source.path, node.occurrence), ()):
            identity = _operation_id(site)
            if identity in owners:
                raise ValueError('selected operation assigned twice')
            owners[identity] = PlannedOperation(identity, owner, disposition, site, node,
                                                bindings.get((node.source.path, node.occurrence)))
            result.append(identity)
        return tuple(result)

    def retain(node, reason, *, inactive=False):
        identity = _node_id(node)
        disposition = 'inactive' if inactive else 'deferred'
        operation_ids = tuple(op for child in _walk(node) for op in claim(child, identity, disposition))
        if not inactive:
            issue(node, reason, 'Original subtree, operations and execution domains retained; no target schedule asserted.')
        return ExecutionNode(identity, 'excluded' if inactive else 'deferred_region', node.source.node_id,
                             node.occurrence, operations=operation_ids, reason=reason, original=node)

    def ws_candidate(node):
        if node.domain_fact is None or node.domain_fact.classification != 'participant_partition':
            return False
        return any(any(token in site.name for token in ('mbarrier', 'named_barrier', 'barrier_arrive',
                       'barrier_wait', 'arrive_barrier'))
                   for n in _walk(node) for site in sites.get((n.source.path, n.occurrence), ()))

    def visit(node):
        if node.status == 'inactive' or node.context.empty:
            return retain(node, 'inactive_selected_region', inactive=True)
        syntax = node.syntax
        if node.occurrence in marked or (syntax is not None and syntax.kind == 'attribute'
                                        and syntax.attribute('attr_key') == WS_SCOPE_ATTRIBUTE):
            return retain(node, 'ws_conversion_deferred')
        if ws_candidate(node):
            return retain(node, 'ws_candidate_conversion_deferred')
        if node.status == 'unknown_context' or node.kind == 'unsupported':
            return retain(node, 'structure_context_deferred')
        if node.kind in ('branch', 'domain_group', 'execution_group'):
            return retain(node, 'thread_partition_deferred' if node.participation is not None
                          else 'coordinate_branch_deferred')
        if node.loop is not None and node.loop.execution in ('parallel_element', 'serial_element'):
            return retain(node, 'element_aggregation_pending')
        stages = None
        if node.loop is not None and node.loop.execution == 'temporal':
            annotations = dict(syntax.attribute('annotations', {}) or {}) if syntax else {}
            value = annotations.get('tl_pipelined_num_stages')
            if value is not None:
                if type(value) is int or type(value).__name__ == 'IntImm':
                    stages = int(value)
                else:
                    return retain(node, 'pipeline_stages_unresolved')
                if stages < 0:
                    return retain(node, 'pipeline_stages_unresolved')
                if stages == 0:
                    stages = None
            if node.loop.numeric_extent is None or node.loop.numeric_minimum is None:
                issue(node, 'symbolic_loop_header', 'Symbolic loop header preserved; concrete Program trip binding not established.')
        children = tuple((role, visit(child)) for role, child in node.children)
        ids = claim(node, _node_id(node), 'retained')
        kind, reason = ('operation' if ids and not children else 'sequence'), ''
        if node.loop is not None and node.loop.execution == 'temporal':
            kind = 'serial_loop'
            if stages is not None:
                descendants = tuple(n for _, child in children for n in _walk(child))
                if any(n.kind in ('serial_loop', 'pipeline_loop', 'deferred_region') for n in descendants):
                    kind, reason = 'deferred_region', 'pipeline_body_not_normalized'
                    issue(node, reason, 'Pipeline body contains a nested loop or a locally deferred transformation.')
                else:
                    kind = 'pipeline_loop'
        return ExecutionNode(_node_id(node), kind, node.source.node_id, node.occurrence,
                             children, ids, reason, stages, node)

    root = visit(selected.normalized_root)
    deferred_owners = set()
    def mark_deferred(node, inherited=False):
        pending = inherited or node.kind == 'deferred_region'
        if pending:
            deferred_owners.add(node.node_id)
        for _, child in node.children:
            mark_deferred(child, pending)
    mark_deferred(root)
    # A normalized child remains inspectable under a deferred parent, but is not
    # independently consumable as part of that unfinished target region.
    owners = {key: replace(value, disposition='deferred')
              if value.owner in deferred_owners and value.disposition != 'inactive' else value
              for key, value in owners.items()}
    mappings = [(s, o, target, 'deferred' if target in deferred_owners and status != 'inactive' else status)
                for s, o, target, status in mappings]
    if len(owners) != len(selected.operation_sites):
        raise ValueError('selected operation ownership is incomplete')
    return ExecutionStructure(uuid4().hex, selected, root, tuple(owners.values()), tuple(mappings), tuple(diagnostics))
