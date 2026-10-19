"""Shared interpretation-completeness contract for model, joint and reports."""

from .contracts import InterpretationGap


def merge_gaps(*collections):
    """Deduplicate propagation, never distinct effects at the same source node."""
    records = {}
    for collection in collections:
        for gap in collection:
            if not isinstance(gap, InterpretationGap):
                raise TypeError("gap collection contains a non-contract record")
            previous = records.get(gap.gap_id)
            if previous is not None and previous != gap:
                raise RuntimeError("conflicting interpretation-gap identity: " + gap.gap_id)
            records.setdefault(gap.gap_id, gap)
    return tuple(records.values())


def completeness_payload(gaps):
    gaps = merge_gaps(gaps)
    return {
        "status": "partial" if gaps else "complete",
        # This first contract does not authorize numerical partial estimates.
        "unavailable_outputs": list(dict.fromkeys(
            ["latency", "timeline"] + [output for gap in gaps for output in gap.affected_outputs]
        )) if gaps else [],
        "gaps": [{"id": gap.gap_id, "category": gap.category, "rule": gap.rule,
                  "reason": gap.reason, "sources": [s.node_id for s in gap.sources],
                  "scope": [s.node_id for s in gap.scope], "operations": list(gap.operations),
                  "affected_outputs": list(gap.affected_outputs)} for gap in gaps],
    }
