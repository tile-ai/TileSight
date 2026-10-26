"""P1: identify Pipeline scopes and plan serial body instances.

Source operations and access expressions remain immutable. This pass neither
infers dependencies nor computes costs. Guarded and participant groups retain
alternatives without asserting a serial order between their arms.
"""
import json
from dataclasses import replace
from uuid import uuid4

from ..contracts import SelectedStructureResult
from ..structure import WS_SCOPE_ATTRIBUTE
from .contracts import (ExecutionNode, ExecutionStructure, PlannedOperation, PlanDiagnostic,
                        OperationInstance, LoopExpansion, PipelineScope)
from .loop_instances import binding_key, cost_weight, integer_header, iterations


def _walk(node):
    yield node
    for _, child in node.children:
        yield from _walk(child)


def _source_id(node):
    return 'source:' + '.'.join(map(str, node.occurrence))


def _node_id(node, bindings=()):
    return 'execution:' + '.'.join(map(str, node.occurrence)) + ':' + binding_key(bindings)


def _operation_id(site):
    return 'operation:' + json.dumps([site.source.path, site.occurrence, site.expression_path],
                                     separators=(',', ':'), ensure_ascii=True)


def _pipeline_annotation(node):
    annotations = dict(node.syntax.attribute('annotations', {}) or {}) if node.syntax else {}
    return node.loop is not None and 'tl_pipelined_num_stages' in annotations, annotations.get('tl_pipelined_num_stages')


def normalize_execution_structure(selected, *, inner_loop_mode='cap16'):
    if not isinstance(selected, SelectedStructureResult):
        raise TypeError('execution structure requires SelectedStructureResult')
    if inner_loop_mode not in ('full', 'cap16'):
        raise ValueError('inner_loop_mode must be full or cap16')
    nodes = tuple(_walk(selected.normalized_root))
    by_key = {(n.source.path, n.occurrence): n for n in nodes}
    if len(by_key) != len(nodes):
        raise ValueError('duplicate source occurrence')
    issuers = {(b.source.path, b.occurrence): b for b in selected.issuers.bindings} if selected.issuers else {}
    sites, inventory = {}, []
    for site in selected.operation_sites:
        key = (site.source.path, site.occurrence)
        if key not in by_key:
            raise ValueError('operation has no selected contextual occurrence')
        sites.setdefault(key, []).append(site)
        inventory.append(PlannedOperation(_operation_id(site), _source_id(by_key[key]), 'inactive',
                                          site, by_key[key], issuers.get(key)))
    marked = {g.marker_occurrence for g in selected.ws_groups}
    mappings, diagnostics, instances, expansions, scopes = [], [], [], [], []

    def issue(node, bindings, code, explanation):
        diagnostics.append(PlanDiagnostic(code, _node_id(node, bindings), node.source.node_id, explanation))

    def claim(node, owner, disposition, bindings, pipeline_id):
        mappings.append((node.source.node_id, node.occurrence, owner, disposition))
        result = []
        if disposition == 'inactive':
            return ()
        for site in sites.get((node.source.path, node.occurrence), ()):
            source = _operation_id(site)
            identity = source + ':instance:' + binding_key(bindings)
            instances.append(OperationInstance(identity, source, owner, pipeline_id, bindings,
                                                cost_weight(bindings), disposition))
            result.append(identity)
        return tuple(result)

    def retain(node, reason, bindings, pipeline_id, *, inactive=False):
        identity = _node_id(node, bindings)
        disposition = 'inactive' if inactive else 'deferred'
        operation_ids = tuple(op for child in _walk(node)
                              for op in claim(child, identity, disposition, bindings, pipeline_id))
        for child in _walk(node):
            if _pipeline_annotation(child)[0]:
                scopes.append(PipelineScope(_node_id(child, bindings), child.source.node_id, disposition))
        if not inactive:
            issue(node, bindings, reason, 'Source subtree and operations retained; target projection remains local and pending.')
        return ExecutionNode(identity, 'excluded' if inactive else 'deferred_region', node.source.node_id,
                             node.occurrence, operations=operation_ids, reason=reason, original=node, pipeline_id=pipeline_id)

    def ws_candidate(node):
        if node.domain_fact is None or node.domain_fact.classification != 'participant_partition':
            return False
        return any(any(token in site.name for token in ('mbarrier', 'named_barrier', 'barrier_arrive',
                       'barrier_wait', 'arrive_barrier'))
                   for n in _walk(node) for site in sites.get((n.source.path, n.occurrence), ()))

    def visit(node, bindings=(), pipeline_id=None):
        if node.status == 'inactive' or node.context.empty:
            return retain(node, 'inactive_selected_region', bindings, pipeline_id, inactive=True)
        syntax = node.syntax
        if node.occurrence in marked or (syntax is not None and syntax.kind == 'attribute'
                                        and syntax.attribute('attr_key') == WS_SCOPE_ATTRIBUTE):
            return retain(node, 'ws_conversion_deferred', bindings, pipeline_id)
        if ws_candidate(node):
            return retain(node, 'ws_candidate_conversion_deferred', bindings, pipeline_id)
        if node.status == 'unknown_context' or node.kind == 'unsupported':
            return retain(node, 'structure_context_deferred', bindings, pipeline_id)
        annotated, stage_value = _pipeline_annotation(node)
        identity = _node_id(node, bindings)
        stages = None
        if annotated:
            if pipeline_id is not None:
                return retain(node, 'nested_pipeline_deferred', bindings, pipeline_id)
            if not (type(stage_value) is int or type(stage_value).__name__ == 'IntImm') or int(stage_value) < 0:
                return retain(node, 'pipeline_stages_unresolved', bindings, pipeline_id)
            stages = int(stage_value)
            pipeline_id = identity
            scopes.append(PipelineScope(identity, node.source.node_id, 'identified'))
        element = node.loop is not None and node.loop.execution in ('parallel_element', 'serial_element')
        if node.loop is not None and syntax is not None:
            from tilelang import tvm
            element = element or syntax.attribute('kind') == tvm.tirx.ForKind.VECTORIZED
        temporal = node.loop is not None and node.loop.execution == 'temporal' and not element
        if temporal and pipeline_id is not None and not annotated:
            minimum = integer_header(node.loop.minimum, bindings)
            extent = integer_header(node.loop.extent, bindings)
            if minimum is None or extent is None or extent < 0:
                expansions.append(LoopExpansion(identity, node.source.node_id, pipeline_id, minimum, extent,
                                                None, inner_loop_mode, 'deferred'))
                return retain(node, 'inner_serial_header_unresolved', bindings, pipeline_id)
            count = extent if inner_loop_mode == 'full' else min(extent, 16)
            expansions.append(LoopExpansion(identity, node.source.node_id, pipeline_id, minimum, extent,
                                            count, inner_loop_mode, 'exact' if count == extent else 'representative'))
            ids = claim(node, identity, 'retained', bindings, pipeline_id)
            children = tuple((str(binding.representative_index) + ':' + role,
                              visit(child, bindings + (binding,), pipeline_id))
                             for binding in iterations(node, minimum, extent, inner_loop_mode)
                             for role, child in node.children)
            if extent == 0:
                for _, child in node.children:
                    for item in _walk(child):
                        claim(item, identity, 'inactive', bindings, pipeline_id)
            return ExecutionNode(identity, 'serial_instances', node.source.node_id, node.occurrence,
                                 children, ids, original=node, pipeline_id=pipeline_id)
        ids = claim(node, identity, 'retained', bindings, pipeline_id)
        children = tuple((role, visit(child, bindings, pipeline_id)) for role, child in node.children)
        kind = 'operation' if ids and not children else 'sequence'
        if annotated:
            kind = 'pipeline_loop'
        elif element:
            kind = 'element_domain'
        elif temporal:
            kind = 'serial_loop'
        elif node.kind in ('branch', 'domain_group', 'execution_group'):
            kind = 'participant_group' if node.participation is not None else 'guarded_group'
            if kind == 'guarded_group':
                issue(node, bindings, 'guarded_projection_pending', 'Alternatives and predicates retained; P2 must project coordinate guards.')
        if temporal and (node.loop.numeric_extent is None or node.loop.numeric_minimum is None):
            issue(node, bindings, 'symbolic_loop_header', 'Symbolic outer loop header retained; concrete Program binding not established.')
        return ExecutionNode(identity, kind, node.source.node_id, node.occurrence, children, ids,
                             stages=stages, original=node, pipeline_id=pipeline_id)

    root = visit(selected.normalized_root)
    if len({i.instance_id for i in instances}) != len(instances):
        raise ValueError('duplicate target operation instance')
    dispositions = {}
    for instance in instances:
        old = dispositions.get(instance.source_operation_id)
        dispositions[instance.source_operation_id] = 'retained' if 'retained' in (old, instance.disposition) else 'deferred'
    inventory = tuple(replace(o, disposition=dispositions.get(o.operation_id, 'inactive')) for o in inventory)
    return ExecutionStructure(uuid4().hex, selected, root, inventory, tuple(mappings), tuple(diagnostics),
                              tuple(instances), tuple(expansions), tuple(scopes), inner_loop_mode)
