"""Contract resolved zero-work barrier flips; no parsing or counter inference.

Source accounting supplies a complete conjunction in one canonical domain.
This module neither assigns generations nor installs backend dependencies.
"""
from dataclasses import replace

from ..contracts import BarrierHandoffRelations, TypedRelation


def contract_handoff(handoff):
    """Keep applicability and endpoint meaning while eliminating a flip.

    All required incoming legs connect to every observing successor. Empty
    unknown conjunctions are not initial tokens. A problem stays local to this
    handoff; never turn partial input into a complete candidate dependency set.
    """
    gaps = list(handoff.gaps)
    if handoff.context.coordinate is None or handoff.context.applicability is None:
        gaps.append("barrier_handoff_context_not_resolved")
    for leg in handoff.incoming + handoff.outgoing:
        if leg.context is not handoff.context:
            gaps.append("barrier_handoff_leg_context_mismatch")
        if type(leg.distance) is not int:
            gaps.append("barrier_handoff_leg_distance_not_resolved")
    if handoff.initially_satisfied:
        if handoff.incoming:
            gaps.append("barrier_handoff_initial_state_has_predecessors")
    elif not handoff.incoming:
        gaps.append("barrier_handoff_predecessors_not_resolved")
    if gaps:
        return BarrierHandoffRelations(handoff, gaps=tuple(dict.fromkeys(gaps)))
    if handoff.initially_satisfied:
        return BarrierHandoffRelations(handoff)

    relations = {}
    for before in handoff.incoming:
        for after in handoff.outgoing:
            distance = before.distance + after.distance
            sources = tuple(dict.fromkeys(before.sources + after.sources))
            key = (before.endpoint, after.endpoint, distance)
            if key in relations:
                previous = relations[key]
                relations[key] = replace(previous, sources=tuple(dict.fromkeys(
                    previous.sources + sources)))
            else:
                relations[key] = TypedRelation(
                    source=before.endpoint, target=after.endpoint,
                    scope=handoff.context.scope, distance=distance,
                    rule="barrier_generation_handoff", sources=sources,
                    launch=handoff.context.launch,
                )
    return BarrierHandoffRelations(handoff, tuple(relations.values()))
