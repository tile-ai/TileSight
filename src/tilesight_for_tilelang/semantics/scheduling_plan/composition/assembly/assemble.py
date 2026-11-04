"""Partition A chains and project B relations without revisiting compiler IR."""
from dataclasses import replace
from types import MappingProxyType

from ..reduction import validate_reduction
from ..reduction_contracts import ReductionPlan
from ..chains.contracts import ChainAnalysis
from .contracts import (Region, Segment, Placement, RelationDisposition,
                        ParticipantRecord, CompositionPlan)


def assemble_chains(layout, analysis):
    if not isinstance(layout, ReductionPlan) or not isinstance(analysis, ChainAnalysis):
        raise TypeError('C requires ReductionPlan and ChainAnalysis')
    if analysis.layout is not layout:
        raise ValueError('C requires B from this exact A product')
    validate_reduction(layout)
    if set(analysis.chains) != set(layout.chains):
        raise ValueError('B chain inventory differs from A')
    segments, placements, requirements, visited = {}, {}, [], set()
    inactive = []
    ordered = {}

    def place(identity, region, chain, item, index, kind):
        if identity in placements:
            raise ValueError('endpoint placed twice: ' + identity)
        placements[identity] = Placement(identity, region, chain, item, index, kind)

    def chain(ref):
        if ref in visited:
            raise ValueError('C chain referenced twice: ' + ref)
        visited.add(ref)
        value = layout.chains[ref]
        # A group is a source position, not a completion fence.
        ordered[ref] = not any(i.kind in ('group_boundary', 'deferred') for i in value.items)
        children, pending = [], []

        def flush():
            if not pending:
                return
            identity = 'segment:' + ref + ':' + str(len(children))
            ids = tuple(i for _, item in pending for i in item.instance_ids)
            segments[identity] = Segment(identity, ref, tuple(i.item_id for _, i in pending), ids)
            for index, item in pending:
                for instance in item.instance_ids:
                    place(instance, identity, ref, item.item_id, index, 'operation')
            children.append(('item', Region(identity, 'segment', reference=identity)))
            pending.clear()

        for index, item in enumerate(value.items):
            if item.kind == 'inactive':
                inactive.append((ref, item.item_id, index, item.instance_ids))
                continue
            if item.kind == 'operations':
                pending.append((index, item))
                continue
            flush()
            if item.kind == 'loop_boundary':
                loop = layout.loops[item.target_ref]
                body = (('body', chain(loop.body_chain)),) if loop.body_chain else ()
                region = Region(loop.loop_id, 'analyzed_loop' if loop.p2_scope_ref else 'outer_loop',
                    body, loop.loop_id, loop.context_refs,
                    'pipeline_body' if loop.p2_scope_ref else 'serial_repetition')
                if item.item_id not in analysis.boundaries:
                    raise ValueError('B lost loop boundary: ' + item.item_id)
                place(item.item_id, region.region_id, ref, item.item_id, index, 'loop_boundary')
            elif item.kind == 'group_boundary':
                group = layout.groups[item.target_ref]
                region = Region(group.group_id, 'group',
                    tuple((str(v.ordinal) + ':' + v.role, chain(v.chain_ref)) for v in group.variants),
                    group.group_id, tuple(v.context_ref for v in group.variants), group.composition)
                requirements.append((group.group_id, 'compound_group_target_projection_pending'))
            elif item.kind == 'deferred':
                region = Region(item.item_id, item.kind, reference=item.item_id, contexts=item.context_refs)
                requirements.append((item.item_id, 'deferred_region_not_emitted'))
            else:
                raise ValueError('unknown A item: ' + item.kind)
            children.append(('item', region))
        flush()
        return Region(ref, 'sequence' if ordered[ref] else 'source_chain', tuple(children),
            reference=ref, ordering='complete_before_next' if ordered[ref] else 'source_positions_only')

    root = chain(layout.root_chain)
    expected = set(analysis.consumed_instances) | set(analysis.boundaries)
    if set(placements) != expected or visited != set(layout.chains):
        raise ValueError('C placement differs from B consumption')
    local = {ref: [] for ref in segments}
    dispositions = []
    for edge in analysis.dependencies:
        if edge.distance != 0:
            raise ValueError('B must not contain cycle distances')
        source, target = placements[edge.source], placements[edge.target]
        disposition, witness = 'cross_region', ()
        if source.region_id == target.region_id and source.kind == target.kind == 'operation':
            disposition = 'segment'
            local[source.region_id].append(edge)
        elif (source.chain_id == target.chain_id and ordered[source.chain_id]
              and source.item_index < target.item_index):
            hard = tuple(i.item_id for i in layout.chains[source.chain_id].items[
                source.item_index:target.item_index + 1] if i.kind == 'loop_boundary')
            if hard:
                disposition = 'sequence_covered'
                witness = (source.chain_id, source.item_id, target.item_id, hard)
        dispositions.append(RelationDisposition(edge, disposition, source.region_id, target.region_id, witness))
        if disposition == 'cross_region':
            requirements.append((edge.source, edge.target, 'cross_region_target_constraint_pending'))
    segments = {ref: replace(s, dependencies=tuple(local[ref])) for ref, s in segments.items()}
    projected_domains = {o.endpoint.endpoint_id:o.domain for o in analysis.operations}
    instance_domains = {i.instance_id:i.participants
                        for i in layout.pipeline_output.execution.instances}
    # Export the complete frozen instance inventory.  ProgramDraft selects its
    # retained ordinary subset after P2 has replaced loop bodies with periodic
    # event identities; restricting this table to dependency endpoints would
    # lose pure expression/value operations that P3-C still places.
    retained_ids = set(instance_domains)
    participant_records = tuple(ParticipantRecord(identity,
        projected_domains.get(identity, instance_domains.get(identity)),
        'p3_b' if identity in projected_domains else 'p1_frozen_fallback')
        for identity in sorted(retained_ids))
    return CompositionPlan(layout, analysis, root, MappingProxyType(segments),
        MappingProxyType(placements), tuple(dispositions), participant_records,
        inactive_items=tuple(inactive),
        target_requirements=tuple(requirements))
