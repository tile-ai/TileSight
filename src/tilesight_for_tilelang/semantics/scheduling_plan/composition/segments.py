"""P3-B: independent local analysis, with no compound boundary API."""
from collections import Counter
from types import MappingProxyType

from .contracts import SegmentAnalysis
from .facts import collect_facts
from .segment_analysis import SegmentAnalyzer


def analyze_segments(layout, *, facts=None):
    facts = collect_facts(layout) if facts is None else facts
    analyzer = SegmentAnalyzer(facts)
    segments = {s.segment_id: analyzer.analyze(s) for s in layout.segments}
    evaluations = {}
    ownership = {o.instance_id: o for o in layout.ownership}

    def visit(node):
        if node.local_instance_ids and node.kind not in ('deferred', 'inactive', 'empty'):
            placements = {ownership[i].placement for i in node.local_instance_ids}
            if len(placements) != 1:
                raise ValueError('local evaluation has inconsistent placement')
            evaluations[node.region_id] = analyzer.evaluate_local(
                node.region_id, node.local_instance_ids, placements.pop())
        if node.kind not in ('deferred', 'inactive', 'empty'):
            for _, child in node.children:
                visit(child)
    visit(layout.root)
    units = (*segments.values(), *evaluations.values())
    counts = Counter(i for unit in units for i in unit.instance_ids)
    required = {i for i, o in ownership.items() if o.placement not in ('p2_body', 'inactive', 'deferred')}
    if set(counts) != required or any(n != 1 for n in counts.values()) or analyzer.consumed != required:
        raise ValueError('P3-B units must consume every P3-owned instance exactly once')
    unit_of = {i: u.unit_id for u in units for i in u.instance_ids}
    external = tuple(e for e in facts.scalar_relations if unit_of.get(e.source) != unit_of.get(e.target))
    return SegmentAnalysis(layout, MappingProxyType(segments), MappingProxyType(evaluations),
                           tuple(sorted(required)), external, facts.diagnostics)
