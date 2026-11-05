"""P1: identify Pipeline scopes and plan serial body instances.

Source operations and access expressions remain immutable. This pass neither
infers dependencies nor computes costs. Guarded and participant groups retain
alternatives without asserting a serial order between their arms.
"""
import json
from dataclasses import replace
from uuid import uuid4

from ..contracts import SelectedStructureResult
from ..value_binding import operation_identity
from .contracts import (ExecutionNode, ExecutionStructure, PlannedOperation, PlanDiagnostic,
                        OperationInstance, LoopExpansion, PipelineScope)
from .loop_instances import binding_key, cost_weight, integer_header, iterations


def _walk(node):
    yield node
    for _, child in node.children:
        yield from _walk(child)


def _source_id(node):
    return 'source:' + '.'.join(map(str, node.occurrence))


def _node_id(node, bindings=(), segment=None):
    return 'execution:' + '.'.join(map(str, node.occurrence)) + ':' + binding_key(bindings) + (':segment:' + segment.key if segment else '')


def _operation_id(site):
    return operation_identity(site)


def _pipeline_annotation(node):
    annotations = dict(node.syntax.attribute('annotations', {}) or {}) if node.syntax else {}
    return node.loop is not None and 'tl_pipelined_num_stages' in annotations, annotations.get('tl_pipelined_num_stages')


def _extent_bounds(plan, loop):
    if plan.mean_occurrences is None:
        return None
    found = next((e for e in plan.loop_extents if e.source == loop.source.node_id), None)
    if found is None or loop.minimum.value is None:
        return None
    return loop.minimum.value, found.maximum_extent


def _average_weights(instances, plans, mode):
    if mode != 'cap16':
        return instances
    from collections import Counter
    from fractions import Fraction
    counts = Counter(i.aggregation_ref for i in instances if i.disposition == 'retained')
    compressed = {i.aggregation_ref for i in instances if any(b.actual_value is None for b in i.bindings)}
    averages = {p['aggregation_ref']: p['plan'].mean_occurrences for p in plans}
    result = []
    for item in instances:
        ref = item.aggregation_ref
        if ref not in compressed or ref not in averages or not counts[ref]:
            result.append(item)
            continue
        mean = averages[ref]
        weight = None if mean is None else Fraction(*mean) / counts[ref]
        result.append(replace(item, cost_weight=None if weight is None else (weight.numerator, weight.denominator)))
    return result


def normalize_execution_structure(selected, *, inner_loop_mode='cap16'):
    if not isinstance(selected, SelectedStructureResult):
        raise TypeError('execution structure requires SelectedStructureResult')
    if inner_loop_mode not in ('full', 'cap16'):
        raise ValueError('inner_loop_mode must be full or cap16')
    from .representative_cta import plan_representative_cta
    representative_cta = plan_representative_cta(selected)
    if representative_cta.status == 'chosen':
        from ..branch_selection import select_branches
        selected = select_branches(selected,
                                   coordinate_bindings=representative_cta.coordinate_bindings)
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
    ws_prepared = []
    mappings, diagnostics, instances, expansions, scopes = [], [], [], [], []
    segments, parameters, multiplicity_inputs, slot_inputs = [], [], {}, {}

    def issue(node, bindings, code, explanation, segment=None):
        diagnostics.append(PlanDiagnostic(code, _node_id(node, bindings, segment), node.source.node_id, explanation))

    def claim(node, owner, disposition, bindings, pipeline_id, segment=None, pipeline_node=None, guards=()):
        mappings.append((node.source.node_id, node.occurrence, owner, disposition))
        result = []
        if disposition == 'inactive':
            return ()
        for site in sites.get((node.source.path, node.occurrence), ()):
            source = _operation_id(site)
            identity = source + ':instance:' + binding_key(bindings) + (':segment:' + segment.key if segment else '')
            instances.append(OperationInstance(identity, source, owner, pipeline_id, bindings,
                                                cost_weight(bindings), disposition, segment.key if segment else None,
                                                source + ":aggregate:" + pipeline_id if pipeline_id else None))
            if pipeline_id and pipeline_node is not None:
                multiplicity_inputs[(source, pipeline_id)] = (node, pipeline_node, segment, guards)
            result.append(identity)
        return tuple(result)

    def retain(node, reason, bindings, pipeline_id, segment=None, *, inactive=False):
        identity = _node_id(node, bindings, segment)
        disposition = 'inactive' if inactive else 'deferred'
        operation_ids = tuple(op for child in _walk(node)
                              for op in claim(child, identity, disposition, bindings, pipeline_id, segment))
        for child in _walk(node):
            if _pipeline_annotation(child)[0]:
                scopes.append(PipelineScope(_node_id(child, bindings, segment), child.source.node_id, disposition))
        if not inactive:
            issue(node, bindings, reason, 'Source subtree and operations retained; target projection remains local and pending.', segment)
        return ExecutionNode(identity, 'excluded' if inactive else 'deferred_region', node.source.node_id,
                             node.occurrence, operations=operation_ids, reason=reason, original=node, pipeline_id=pipeline_id, segment_id=segment.key if segment else None)

    def visit(node, bindings=(), pipeline_id=None, segment=None, pipeline_node=None, guards=(), segmented=False):
        if node.ws is not None:
            from .ws.prepare import prepare_ws
            identity = _node_id(node, bindings, segment)
            prepared = prepare_ws(node, inventory, boundary_ref=identity, bindings=bindings, mode=inner_loop_mode, incoming_guards=guards, query_index=selected.queries.index, structure_nodes=nodes,
                                  compiler_layout_facts=selected.compiler_layout_facts)
            ws_prepared.append(prepared)
            diagnostics.extend(prepared.diagnostics)
            ids = []
            for op in prepared.operations:
                # Readiness isolation only: P1 has prepared the operation, but
                # the ordinary solver must not schedule a WS protocol.
                if op.activation == 'inactive':
                    continue
                instances.append(OperationInstance(op.instance_id, op.source_operation_id, identity,
                    None, op.bindings, op.cost_weight, 'deferred', participants=op.participants))
                ids.append(op.instance_id)
            for child in _walk(node):
                mappings.append((child.source.node_id, child.occurrence, identity,
                    'inactive' if child.context.empty else 'ws_prepared'))
            return ExecutionNode(identity, 'ws_scope', node.source.node_id, node.occurrence,
                operations=tuple(ids), reason='pending_ws_solver', original=node)
        if node.status == 'inactive' or node.context.empty:
            if any(child is not node and child.ws is not None for child in _walk(node)):
                identity = _node_id(node, bindings, segment)
                claim(node, identity, 'inactive', bindings, pipeline_id, segment)
                children = tuple((label, visit(child, bindings, pipeline_id, segment, pipeline_node, guards))
                                 for label, child in node.children)
                return ExecutionNode(identity, 'sequence', node.source.node_id, node.occurrence,
                    children=children, reason='inactive_ws_container', original=node)
            return retain(node, 'inactive_selected_region', bindings, pipeline_id, segment, inactive=True)
        syntax = node.syntax
        if (node.loop is not None and node.loop.execution == 'temporal' and
                integer_header(node.loop.extent, bindings) == 0 and
                not any(child.ws is not None for child in _walk(node))):
            return retain(node, 'proven_zero_trip_loop', bindings, pipeline_id, segment, inactive=True)
        if node.status == 'unknown_context' or node.kind == 'unsupported':
            return retain(node, 'structure_context_deferred', bindings, pipeline_id, segment)
        annotated, stage_value = _pipeline_annotation(node)
        identity = _node_id(node, bindings, segment)
        stages = None
        if annotated:
            if pipeline_id is not None:
                return retain(node, 'nested_pipeline_deferred', bindings, pipeline_id, segment)
            if not (type(stage_value) is int or type(stage_value).__name__ == 'IntImm') or int(stage_value) < 0:
                return retain(node, 'pipeline_stages_unresolved', bindings, pipeline_id, segment)
            if not segmented:
                from .pipeline_segments import plan_segments
                parts = tuple(replace(part, key=node.source.node_id + ":" + json.dumps(node.occurrence) + ":" + part.key) for part in plan_segments(node))
                if parts:
                    segments.extend(dict(pipeline_source=node.source.node_id, occurrence=node.occurrence, plan=part) for part in parts)
                    children = tuple((part.key, visit(node, bindings, None, part, node, guards, True)) for part in parts)
                    return ExecutionNode(identity, 'pipeline_segments', node.source.node_id, node.occurrence,
                                         children, original=node)
            stages = int(stage_value)
            pipeline_node = node
            slot_inputs[(node.source.node_id, node.occurrence)] = node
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
            averaged = False
            if (minimum is None or extent is None) and inner_loop_mode == 'cap16':
                from .multiplicities import analyze_operation
                # Include the current loop through a descendant's captured domain.
                descendant = next((n for n in _walk(node) if any(a.variable.same_as(node.loop.variable)
                                   for a in n.context.axes)), None)
                if descendant is not None:
                    proposal = analyze_operation(descendant, pipeline_node,
                        minimum=segment.minimum if segment else None,
                        extent=segment.extent if segment else None, guards=guards)
                    # Contract adapter below is kept in one helper.
                    bounds = _extent_bounds(proposal, node.loop)
                    if bounds is not None:
                        minimum, extent = bounds
                        averaged = True
            if minimum is None or extent is None or extent < 0:
                expansions.append(LoopExpansion(identity, node.source.node_id, pipeline_id, minimum, extent,
                                                None, inner_loop_mode, 'deferred'))
                return retain(node, 'inner_serial_header_unresolved', bindings, pipeline_id, segment)
            count = extent if inner_loop_mode == 'full' else min(extent, 16)
            expansions.append(LoopExpansion(identity, node.source.node_id, pipeline_id, minimum, extent,
                                            count, inner_loop_mode, 'averaged' if averaged else ('exact' if count == extent else 'representative')))
            ids = claim(node, identity, 'retained', bindings, pipeline_id, segment, pipeline_node, guards)
            children = tuple((str(binding.representative_index) + ':' + role,
                              visit(child, bindings + (binding,), pipeline_id, segment, pipeline_node, guards))
                             for binding in iterations(node, minimum, extent, inner_loop_mode, force_representative=averaged)
                             for role, child in node.children)
            if extent == 0:
                for _, child in node.children:
                    for item in _walk(child):
                        claim(item, identity, 'inactive', bindings, pipeline_id, segment)
            return ExecutionNode(identity, 'serial_instances', node.source.node_id, node.occurrence,
                                 children, ids, original=node, pipeline_id=pipeline_id, segment_id=segment.key if segment else None)
        ids = claim(node, identity, 'retained', bindings, pipeline_id, segment, pipeline_node, guards)
        from .pipeline_segments import choice_for
        choice = choice_for(segment, node) if segment else None
        child_results = []
        for role, child in node.children:
            if choice is not None and role in ('then', 'else') and role != choice:
                child_results.append((role, retain(child, 'segment_excluded_arm', bindings, pipeline_id, segment, inactive=True)))
                continue
            child_guards = guards
            if choice is None and node.execution_condition is not None:
                condition = node.execution_condition.condition.value
                if role in ('then', 'else'):
                    from tilelang import tvm
                    child_guards += (None if condition is None else (condition if role == 'then' else tvm.tirx.Not(condition)),)
            child_results.append((role, visit(child, bindings, pipeline_id, segment, pipeline_node, child_guards)))
        children = tuple(child_results)
        kind = 'operation' if ids and not children else 'sequence'
        if annotated:
            kind = 'pipeline_loop'
        elif element:
            kind = 'element_domain'
        elif temporal:
            kind = 'serial_loop'
        elif node.kind in ('branch', 'domain_group', 'execution_group'):
            kind = 'selected_group' if choice is not None else ('participant_group' if node.participation is not None else 'guarded_group')
            if kind == 'guarded_group':
                issue(node, bindings, 'guarded_projection_pending', 'Alternatives and predicates retained; P2 must project coordinate guards.', segment)
        if temporal and (node.loop.numeric_extent is None or node.loop.numeric_minimum is None):
            if node.loop.minimum.value is not None and node.loop.extent.value is not None:
                parameters.append(dict(node_id=identity, source=node.source.node_id,
                    minimum=node.loop.minimum.value, extent=node.loop.extent.value,
                    binding_status='context_binding_pending'))
            else:
                issue(node, bindings, 'symbolic_loop_header', 'Loop header contains unresolved source state.', segment)
        return ExecutionNode(identity, kind, node.source.node_id, node.occurrence, children, ids,
                             stages=stages, original=node, pipeline_id=pipeline_id,
                             segment_id=segment.key if segment else None, effective_domain=segment if annotated else None)

    if representative_cta.status == 'empty':
        root = retain(selected.normalized_root, representative_cta.reason, (), None,
                      inactive=True)
    else:
        root = visit(selected.normalized_root)
        if representative_cta.status == 'unresolved':
            issue(selected.normalized_root, (), representative_cta.reason,
                  'A representative CTA could not be established; coordinate-dependent expressions '
                  'and guarded alternatives remain parameterized in their original contexts.')
    if len({i.instance_id for i in instances}) != len(instances):
        raise ValueError('duplicate target operation instance')
    from .multiplicities import analyze_operation
    from .slot_regions import identify_slot_regions
    plans = []
    for (source, pipeline), (context, owner, part, guards) in multiplicity_inputs.items():
        plan = analyze_operation(context, owner, minimum=part.minimum if part else None,
                                 extent=part.extent if part else None, guards=guards)
        plans.append(dict(aggregation_ref=source + ':aggregate:' + pipeline,
                          source_operation_id=source, pipeline_id=pipeline, plan=plan,
                          work_reference=source, cost_binding='not_run'))
    instances = _average_weights(instances, plans, inner_loop_mode)
    dispositions = {}
    for instance in instances:
        old = dispositions.get(instance.source_operation_id)
        dispositions[instance.source_operation_id] = 'retained' if 'retained' in (old, instance.disposition) else 'deferred'
    inventory = tuple(replace(o, disposition=dispositions.get(o.operation_id, 'inactive')) for o in inventory)
    slots = tuple(replace(f, pipeline_occurrence=owner.occurrence) for owner in slot_inputs.values()
                  for f in identify_slot_regions(owner, inventory))
    result = ExecutionStructure(uuid4().hex, selected, root, inventory, tuple(mappings), tuple(diagnostics),
                              tuple(instances), tuple(expansions), tuple(scopes), inner_loop_mode,
                              tuple(segments), tuple(parameters), slots, tuple(plans), representative_cta)
    from ..participant_domains import specialize_participants
    contexts = {op.operation_id: op.context for op in inventory}
    instances = tuple(replace(instance, participants=specialize_participants(
        contexts[instance.source_operation_id], instance.bindings)) for instance in result.instances)
    result = replace(result, instances=instances)
    from .ws.incoming import attach_incoming
    from .ws.persistent import finalize as finalize_persistent
    result = replace(result, ws_scopes=tuple(finalize_persistent(attach_incoming(s, result, nodes),
        nodes,selected.queries.index) for s in ws_prepared))
    from .conditions import normalize_conditions
    return replace(result, conditional_values=normalize_conditions(result))
