"""Reduce P1 containment bottom-up, keeping P2 loops opaque and reconstructible."""
from types import MappingProxyType

from ..pipeline_contracts import PipelineAnalysis
from ...scoped_context import loop_domain_report
from ...issuers import context_reference
from .reduction_contracts import (
    ChainItem, ReducedChain, CompressionRecord, ReductionContext, GroupVariant,
    ReducedGroup, ReductionOwner, SourceReduction, ReductionPlan)


def walk(node):
    yield node
    for _, child in node.children:
        yield from walk(child)


def reduce_regions(analysis, *, loop_inputs=None):
    if not isinstance(analysis, PipelineAnalysis):
        raise TypeError('reduction requires PipelineAnalysis')
    execution = analysis.execution
    from .inputs import ordinary_loop_inputs
    loop_inputs = ordinary_loop_inputs(analysis) if loop_inputs is None else tuple(loop_inputs)
    plans = {p.boundary_ref:p for p in loop_inputs}
    bindings = {b.scope_id: b for b in analysis.scope_bindings}
    instances = {i.instance_id: i for i in execution.instances}
    nodes = tuple(walk(execution.root))
    if (len(plans) != len(loop_inputs) or len(bindings) != len(analysis.scope_bindings)
            or {p.scope_id for p in analysis.plans} != set(bindings) or len(instances) != len(execution.instances)):
        raise ValueError('duplicate or inconsistent upstream inventory')
    if len({n.node_id for n in nodes}) != len(nodes):
        raise ValueError('duplicate P1 node identity')
    chains, loops, groups, contexts, owners, reductions = {}, {}, {}, {}, {}, {}

    def record(node, action, chain, items=(), ref=None):
        if node.node_id in reductions:
            raise ValueError('source node reduced twice: ' + node.node_id)
        reductions[node.node_id] = SourceReduction(node.node_id, node.source, node.occurrence,
            node.kind, action, chain, tuple(items), ref, tuple((r, c.node_id) for r, c in node.children))

    def own(ids, owner, placement):
        for identity in ids:
            if identity not in instances or identity in owners:
                raise ValueError('missing or multiply owned P1 instance: ' + identity)
            owners[identity] = ReductionOwner(identity, owner, placement)

    def context(node, role, ordinal):
        identity = 'context:' + node.node_id + ':' + str(ordinal)
        original = node.original
        child = node.children[ordinal][1]
        captured = getattr(child.original, 'context', None)
        value = ReductionContext(identity, node.node_id, node.kind, node.source,
            node.occurrence, role, ordinal, getattr(original, 'participation', None),
            getattr(original, 'execution_condition', None),
            loop_domain_report(original.loop) if getattr(original, 'loop', None) is not None else None,
            child.node_id, child.occurrence, context_reference(child.occurrence),
            getattr(captured, 'participants', None), tuple(getattr(captured, 'predicates', ())))
        contexts[identity] = value
        return identity

    def boundary(node):
        return node.node_id in plans or node.kind in (
            'serial_loop', 'pipeline_loop', 'deferred_region', 'excluded', 'ws_scope')

    def has_boundary(node):
        return any(boundary(n) for n in walk(node))

    def nonempty(node):
        if node.kind == 'excluded':
            return False
        return bool(node.operations or boundary(node) or any(nonempty(c) for _, c in node.children))

    def item(node, kind, ctx, ids=(), target=None, placement='body', suffix=''):
        return ChainItem('item:' + node.node_id + suffix, kind, node.node_id,
                         ctx, tuple(ids), target, placement, node)

    def bundle(node, chain, ctx, *, local=False, placement='body'):
        members = (node,) if local else tuple(walk(node))
        ids = tuple(i for n in members for i in n.operations)
        if not ids:
            if not local:
                for n in members:
                    record(n, 'empty_structure', chain)
            return []
        result = item(node, 'operations', ctx, ids, placement=placement,
                      suffix=':local' if local else '')
        own(ids, result.item_id, placement)
        if not local:
            for n in members:
                record(n, 'operation_tree_bundle', chain, (result.item_id,))
        return [result]

    def make_chain(node, parent_loop, ctx, identity=None):
        identity = identity or 'chain:' + node.node_id
        values = visit(node, identity, parent_loop, ctx)
        if identity in chains:
            raise ValueError('duplicate reduced chain: ' + identity)
        chains[identity] = ReducedChain(identity, parent_loop, tuple(values))
        return identity

    def visit(node, chain, parent_loop, ctx):
        if node.node_id not in plans and node.kind in ('excluded', 'deferred_region', 'ws_scope'):
            ids = tuple(i for n in walk(node) for i in n.operations)
            result = item(node, 'inactive' if node.kind == 'excluded' else 'deferred', ctx, ids)
            own(ids, result.item_id, result.kind)
            for n in walk(node):
                record(n, result.kind, chain, (result.item_id,))
            return [result]
        if node.node_id in plans or node.kind in ('serial_loop', 'pipeline_loop'):
            identity = 'loop:' + node.node_id
            plan = plans.get(node.node_id)
            from dataclasses import replace
            header_node = replace(node, operations=plan.header_instance_ids) if plan is not None else node
            header = bundle(header_node, chain, ctx, local=True, placement='loop_header')
            hard = item(node, 'loop_boundary', ctx, target=identity)
            body_ids = tuple(i for _, child in node.children for n in walk(child) for i in n.operations)
            if plan is not None:
                original = (*node.operations, *body_ids)
                if (not set(plan.header_instance_ids) <= set(node.operations) or
                        set(original) != set(plan.header_instance_ids) | set(plan.body_instance_ids) or
                        set(plan.header_instance_ids) & set(plan.body_instance_ids)):
                    raise ValueError('P2 body/header binding differs from P1')
                body_ids = plan.body_instance_ids
                own(body_ids, identity, 'p2_body')
                for _, child in node.children:
                    for n in walk(child):
                        record(n, 'opaque_p2_body', chain, (), identity)
                body_chain = None
            else:
                body_chain = 'chain:' + node.node_id + ':body'
                body = []
                for ordinal, (role, child) in enumerate(node.children):
                    body.extend(visit(child, body_chain, identity, ctx + (context(node, role, ordinal),)))
                chains[body_chain] = ReducedChain(body_chain, identity, tuple(body))
            domain = getattr(node.original, 'loop', None)
            resolved = plan.resolved_domain if plan is not None else None
            loops[identity] = CompressionRecord(identity, node.node_id, node.source,
                node.occurrence, parent_loop, chain, hard.item_id, ctx,
                plan.origin if plan is not None else 'outer_serial',
                loop_domain_report(domain) if domain is not None else None,
                node.effective_domain, resolved, header[0].item_id if header else None,
                tuple(header_node.operations), body_chain, plan.scope_id if plan is not None else None, body_ids)
            record(node, 'opaque_p2_loop' if plan else 'recursive_loop_compression', chain,
                   tuple(x.item_id for x in (*header, hard)), identity)
            return [*header, hard]
        syntax = getattr(getattr(node.original, 'syntax', None), 'kind', None)
        ordered = node.kind in ('pipeline_segments', 'serial_instances') or (
            node.kind == 'sequence' and syntax == 'sequence')
        if not has_boundary(node) and not ordered:
            # Preserve original operand/group semantics for B, not a fake sequence.
            return bundle(node, chain, ctx)
        values = bundle(node, chain, ctx, local=True, placement='local_evaluation')
        grouped = node.kind in ('participant_group', 'guarded_group')
        active = [(ordinal, role, child) for ordinal, (role, child) in enumerate(node.children)
                  if nonempty(child)]
        if grouped and len(active) > 1:
            identity = 'group:' + node.node_id
            variants = []
            for ordinal, (role, child) in enumerate(node.children):
                ref = context(node, role, ordinal)
                child_chain = make_chain(child, parent_loop, ctx + (ref,))
                variants.append(GroupVariant(role, ordinal, ref, child_chain))
            rule = ('unordered_participant_variants' if node.kind == 'participant_group'
                    else 'guarded_alternatives')
            groups[identity] = ReducedGroup(identity, node.node_id, node.kind, tuple(variants), rule)
            values.append(item(node, 'group_boundary', ctx, target=identity))
            action = 'explicit_group_composition'
        else:
            for ordinal, (role, child) in enumerate(node.children):
                next_ctx = ctx if ordered else ctx + (context(node, role, ordinal),)
                values.extend(visit(child, chain, parent_loop, next_ctx))
            action = 'single_arm_context' if grouped else 'flatten_wrapper'
        record(node, action, chain, tuple(x.item_id for x in values))
        return values

    root = make_chain(execution.root, None, ())
    body_ids = {i for b in bindings.values() for i in b.body_instance_ids}
    if {i.instance_id for i in analysis.outside_instances} != set(instances) - body_ids:
        raise ValueError('P2 outside inventory disagrees with scope ownership')
    if set(owners) != set(instances) or set(reductions) != {n.node_id for n in nodes}:
        raise ValueError('reduction lost upstream nodes or instances')
    if {l.p2_scope_ref for l in loops.values() if l.p2_scope_ref} != {p.scope_id for p in loop_inputs}:
        raise ValueError('reduction lost P2 scopes')
    result = ReductionPlan(analysis, root, *(MappingProxyType(x) for x in
        (chains, loops, groups, contexts)), tuple(owners[i.instance_id] for i in execution.instances),
        tuple(reductions[n.node_id] for n in nodes), loop_inputs=loop_inputs)
    validate_reduction(result)
    return result


def validate_reduction(plan):
    """Check reconstruction references without reinterpreting upstream semantics."""
    seen_chains, seen_loops, seen_groups, item_ids = set(), set(), set(), set()
    def chain(ref, parent):
        if ref in seen_chains:
            raise ValueError('chain referenced twice or cyclic: ' + ref)
        seen_chains.add(ref)
        value = plan.chains[ref]
        if value.parent_loop != parent:
            raise ValueError('loop parent mismatch')
        for item in value.items:
            if item.item_id in item_ids or any(c not in plan.contexts for c in item.context_refs):
                raise ValueError('duplicate item or missing context')
            item_ids.add(item.item_id)
            if item.kind == 'loop_boundary':
                loop = plan.loops[item.target_ref]
                if (loop.loop_id in seen_loops or loop.parent_chain != ref or
                        loop.parent_loop != parent or loop.boundary_item != item.item_id):
                    raise ValueError('loop reconstruction mismatch')
                seen_loops.add(loop.loop_id)
                if loop.header_item and loop.header_item not in item_ids:
                    raise ValueError('loop header not before boundary')
                if loop.body_chain:
                    chain(loop.body_chain, loop.loop_id)
            elif item.kind == 'group_boundary':
                group = plan.groups[item.target_ref]
                if group.group_id in seen_groups:
                    raise ValueError('group referenced twice')
                seen_groups.add(group.group_id)
                for variant in group.variants:
                    if variant.context_ref not in plan.contexts:
                        raise ValueError('group context missing')
                    chain(variant.chain_ref, parent)
    chain(plan.root_chain, None)
    if (seen_chains != set(plan.chains) or seen_loops != set(plan.loops)
            or seen_groups != set(plan.groups)):
        raise ValueError('unreachable reconstruction record')
    return True
