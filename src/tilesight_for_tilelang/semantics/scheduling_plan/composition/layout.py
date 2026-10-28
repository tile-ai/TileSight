"""P3-A: retain containment, then partition local ordered sequences.

No source visitor, branch choice, dependency inference or backend call lives here.
"""
from dataclasses import replace

from ..pipeline_contracts import PipelineAnalysis
from .contracts import RegionNode, SegmentInput, InstanceOwnership, RegionLayout


def _nodes(node):
    yield node
    for _, child in node.children:
        yield from _nodes(child)


def _ordered(node):
    # P1 also calls lexical wrappers 'sequence'. Only a real sequence is
    # flattenable; a Let/Allocate/operand container keeps its evaluation scope.
    syntax = node.original.syntax if node.original is not None else None
    return (node.kind == 'pipeline_segments' or
            node.kind == 'sequence' and syntax is not None and syntax.kind == 'sequence')


def partition_regions(analysis):
    if not isinstance(analysis, PipelineAnalysis):
        raise TypeError('region layout requires PipelineAnalysis')
    execution = analysis.execution
    plans = {p.scope_id: p for p in analysis.plans}
    bindings = {b.scope_id: b for b in analysis.scope_bindings}
    instances = {i.instance_id: i for i in execution.instances}
    if len(plans) != len(analysis.plans) or set(plans) != set(bindings):
        raise ValueError('P2 scope references and bindings must agree')
    if len(instances) != len(execution.instances):
        raise ValueError('duplicate P1 instance')
    seen_scopes = set()

    # Step 1 builds the complete containment tree. P2 bodies stay atomic.
    def hierarchy(node):
        identity = 'region:' + node.node_id
        if node.node_id in plans:
            seen_scopes.add(node.node_id)
            binding = bindings[node.node_id]
            if set(node.operations) != set(binding.header_instance_ids):
                raise ValueError('P2 loop header placement disagrees with P1')
            return RegionNode(identity, 'analyzed_loop', node,
                              local_instance_ids=binding.header_instance_ids,
                              scope_id=node.node_id)
        kind = ('outer_loop' if node.kind in ('serial_loop', 'pipeline_loop') else
                'deferred' if node.kind == 'deferred_region' else
                'inactive' if node.kind == 'excluded' else
                'sequence' if _ordered(node) else 'group')
        children = []
        for role, child in node.children:
            nested = hierarchy(child)
            # Only transparent real SeqStmt wrappers may be joined. Retain the
            # role path; lexical scopes, operands and participant groups stay.
            if (kind == 'sequence' and nested.kind == 'sequence'
                    and child.kind == 'sequence' and not nested.local_instance_ids):
                children.extend((role + '/' + nested_role, value)
                                for nested_role, value in nested.children)
            else:
                children.append((role, nested))
        return RegionNode(identity, kind, node, tuple(children), node.operations)

    hierarchy_root = hierarchy(execution.root)
    if seen_scopes != set(plans):
        raise ValueError('P2 scope absent from retained containment tree')

    segments, owners = [], {}

    def claim(ids, owner, placement):
        for identity in ids:
            if identity not in instances or identity in owners:
                raise ValueError('missing or multiply owned P1 instance: ' + identity)
            owners[identity] = InstanceOwnership(identity, owner, placement,
                                                  instances[identity].disposition)

    def loop_free(node):
        return (node.kind not in ('outer_loop', 'analyzed_loop', 'deferred', 'inactive')
                and all(loop_free(child) for _, child in node.children))

    def segment(children, parent, axes):
        body = tuple((role, child.source_node) for role, child in children)
        ids = tuple(op for _, child in body for node in _nodes(child) for op in node.operations)
        if not ids:
            # Structural emptiness is not a proof of zero runtime effects.
            # Preserve source/context/roles, but create no Pipeline candidate.
            first = children[0][1]
            return (replace(first, kind='empty') if len(children) == 1 else
                    RegionNode(first.region_id + ':empty_run', 'empty', first.source_node,
                               children=tuple(children)))
        identity = 'segment:' + str(len(segments))
        value = SegmentInput(identity, parent, body, ids, axes)
        segments.append(value)
        claim(ids, identity, 'segment_body')
        # Full grouped source bodies are in SegmentInput, not duplicated as owners.
        return RegionNode('region:' + identity, 'segment', body[0][1], segment_id=identity)

    # Step 2 partitions independently at each retained structural level.
    def partition(node, axes=(), parent=None):
        if loop_free(node):
            return segment((('body', node),), parent, axes)
        if node.kind == 'analyzed_loop':
            claim(bindings[node.scope_id].body_instance_ids, node.region_id, 'p2_body')
            claim(node.local_instance_ids, node.region_id, 'loop_header')
            return node
        claim(node.local_instance_ids, node.region_id,
              'deferred' if node.kind == 'deferred' else
              'inactive' if node.kind == 'inactive' else
              'loop_header' if node.kind == 'outer_loop' else 'local_evaluation')
        child_axes = axes + (node.source_node.node_id,) if node.kind == 'outer_loop' else axes
        children, pending = [], []

        def flush():
            if pending:
                children.append(('segment', segment(tuple(pending), node.region_id, child_axes)))
                pending.clear()

        for role, child in node.children:
            if node.kind == 'sequence' and loop_free(child):
                pending.append((role, child))
            else:
                flush()
                children.append((role, partition(child, child_axes, node.region_id)))
        flush()
        return replace(node, children=tuple(children))

    root = partition(hierarchy_root)
    if set(owners) != set(instances):
        raise ValueError('region layout lost P1 instances')
    body_ids = {i for b in bindings.values() for i in b.body_instance_ids}
    if {i.instance_id for i in analysis.outside_instances} != set(instances) - body_ids:
        raise ValueError('P2 outside inventory disagrees with scope ownership')
    return RegionLayout(analysis, root, tuple(segments),
                        tuple(owners[i.instance_id] for i in execution.instances))
