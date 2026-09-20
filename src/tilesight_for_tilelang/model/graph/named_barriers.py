"""Unique finite named-barrier generations from source event prerequisites.

The search enumerates control occurrences, not instruction schedules. Ordinary
AND dependencies are compressed into gate prerequisites once. No search order
is published as a scheduling edge. Reset ordering is proved again using only
the resulting real protocol edges, including the last partial generation.
"""
from dataclasses import dataclass
from graphlib import CycleError, TopologicalSorter

from tilesight_for_tilelang.contracts import content_digest
from tilesight_for_tilelang.contracts.source.synchronization import (
    BarrierGeneration, CompletionConstraint, NamedBarrierSearchStats,
    PipelineEvent, is_named_barrier_action, named_generation_reset_error,
)


@dataclass(frozen=True)
class NamedBarrierResolution:
    generations: tuple
    events: tuple
    constraints: tuple
    stats: NamedBarrierSearchStats
    reason: str | None = None


def resolve_named_barriers(*, actions, events, constraints, generations,
                          cta_scope_id, finite_expansion_complete, max_states=20000):
    """Explore every enabled occurrence; ambiguity/blockage/budget fail closed."""
    if type(max_states) is not int or max_states < 1:
        raise ValueError("named barrier max_states must be a positive integer")
    named = tuple(sorted((a for a in actions if is_named_barrier_action(a)), key=lambda a: a.id))
    explored, peak, terminal_count = 0, 0, 0

    def result(reason, published=((), (), ())):
        return NamedBarrierResolution(*published,
            NamedBarrierSearchStats(explored, peak, terminal_count, max_states), reason)

    if not named:
        return result(None)
    by_event = {e.event_id: e for e in events}
    predecessors = {e: set() for e in by_event}
    for edge in constraints:
        if edge.source_event_id not in predecessors or edge.target_event_id not in predecessors:
            return result("named_barrier_missing_event")
        predecessors[edge.target_event_id].add(edge.source_event_id)
    try:
        order = tuple(TopologicalSorter(predecessors).static_order())
    except CycleError:
        return result("named_barrier_non_named_event_cycle")

    starts = tuple(a.id + (".wait_entry" if a.kind == "storage_sync" else ".issue") for a in named)
    if len(set(starts)) != len(starts) or any(e not in by_event for e in starts):
        return result("named_barrier_duplicate_or_missing_occurrence")
    token_bits = {e: 1 << i for i, e in enumerate(starts)}
    release_bits = {}
    for a in named:
        if a.kind == "storage_sync":
            release = a.id + ".release"
            if release not in by_event:
                return result("named_barrier_missing_wait_release")
            release_bits[a.id] = 1 << len(token_bits)
            token_bits[release] = release_bits[a.id]
    # A missing non-named join is an unopened gate, not an unconstrained event.
    completed_waits = {wait for g in generations if g.status == "complete" for wait in g.waiting_event_ids}
    for a in actions:
        if (not is_named_barrier_action(a) and a.kind in {"mbarrier_wait", "storage_sync"}
                and a.id + ".wait_entry" not in completed_waits):
            token_bits[a.id + ".release"] = 1 << len(token_bits)

    requirements, entry_requirements = {}, {}
    for event in order:
        required = 0
        for predecessor in predecessors[event]:
            required |= requirements[predecessor]
        entry_requirements[event] = required
        requirements[event] = required | token_bits.get(event, 0)
    needs = tuple(entry_requirements[start] for start in starts)
    all_required = 0
    for value in requirements.values():
        all_required |= value
    for a in named:
        if (type(a.contribution_count) is not int or a.contribution_count <= 0
                or type(a.expected_arrivals) is not int or a.expected_arrivals <= 0
                or type(a.slot) is not int or a.slot < 0):
            return result("named_barrier_invalid_count_or_slot")

    # A state retains actual occurrence IDs (indices into canonical named[]),
    # complete generation membership and all open gates. Counts alone cannot
    # distinguish different valid pairings.
    initial = (0, (), ())  # available tokens, pending groups, complete groups
    pending_states, seen = [initial], {initial}
    peak = 1
    unique = None
    all_starts = (1 << len(named)) - 1
    while pending_states:
        available, pending, complete = pending_states.pop()
        explored += 1
        if available & all_starts == all_starts:
            terminal_count += 1
            if all_required & ~available:
                return result("named_barrier_unresolved_wait_or_non_named_gate")
            if pending and not finite_expansion_complete:
                return result("named_barrier_partial_without_complete_expansion")
            signature = (pending, complete)
            if unique is None:
                unique = signature
            elif unique != signature:
                return result("named_barrier_generation_ambiguous")
            continue
        enabled = [i for i, required in enumerate(needs)
                   if not available & (1 << i) and not required & ~available]
        if not enabled:
            return result("named_barrier_protocol_blocked")
        for i in enabled:
            action = named[i]
            key = (action.barrier_identity, action.slot)
            groups = {(barrier, slot): members for barrier, slot, members in pending}
            members = groups.get(key, ())
            if any(named[j].expected_arrivals != action.expected_arrivals for j in members):
                return result("named_barrier_generation_count_conflict")
            members = tuple(sorted((*members, i)))
            count = sum(named[j].contribution_count for j in members)
            if count > action.expected_arrivals:
                return result("named_barrier_generation_over_arrival")
            next_available = available | (1 << i)
            next_complete = complete
            if count == action.expected_arrivals:
                number = sum((b, s) == key for b, s, _n, _m in complete)
                next_complete = tuple(sorted((*complete, (*key, number, members))))
                groups.pop(key, None)
                for j in members:
                    next_available |= release_bits.get(named[j].id, 0)
            else:
                groups[key] = members
            next_pending = tuple(sorted((b, s, m) for (b, s), m in groups.items()))
            state = (next_available, next_pending, next_complete)
            if state not in seen:
                if len(seen) >= max_states:
                    return result("named_barrier_state_budget_exhausted")
                seen.add(state)
                pending_states.append(state)
                peak = max(peak, len(pending_states))
    if unique is None:
        return result("named_barrier_no_terminal_mapping")
    pending, complete = unique
    all_groups = list(complete)
    for barrier, slot, members in pending:
        if any(named[i].kind == "storage_sync" for i in members):
            return result("named_barrier_incomplete_waited_generation")
        number = sum((b, s) == (barrier, slot) for b, s, _n, _m in complete)
        all_groups.append((barrier, slot, number, members))
    published_generations, published_events, published_edges = [], [], []
    for barrier, slot, number, members in sorted(all_groups):
        group_id = f"generation:{content_digest((barrier, slot, number))[:24]}"
        # Dynamic IDs are content hashes, not a semantic order. A join must
        # retain the same source representative across equivalent iterations;
        # otherwise the periodic projector sees artificial phase changes.
        # This only canonicalizes publication after exhaustive unique search.
        members = tuple(sorted(members, key=lambda i: (
            named[i].actor_id, named[i].source_fact_id, by_event[starts[i]].endpoint,
            named[i].iteration_coordinates, named[i].id,
        )))
        selected = tuple(named[i] for i in members)
        arrivals = tuple(starts[i] for i in members)
        expected = selected[0].expected_arrivals
        is_complete = sum(a.contribution_count for a in selected) == expected
        release = group_id + ".release" if is_complete else None
        waits = tuple(a.id + ".wait_entry" for a in selected if a.kind == "storage_sync")
        published_generations.append(BarrierGeneration(
            group_id, cta_scope_id, barrier, slot, number, number % 2, expected,
            arrivals, tuple(a.actor_id for a in selected), (), waits, release, (),
            "complete" if is_complete else "unused_partial",
        ))
        if release:
            reference = by_event[arrivals[0]]
            published_events.append(PipelineEvent(
                release, reference.source_fact_id, reference.source_phase_id, "cta.join",
                "release", reference.iteration_coordinates, arrivals,
            ))
            published_edges.extend(CompletionConstraint(event, release,
                "barrier_generation_and_join", (barrier,)) for event in arrivals)
            published_edges.extend(CompletionConstraint(release, a.id + ".release",
                "barrier_wait_release", (barrier,)) for a in selected if a.kind == "storage_sync")

    reason = named_generation_reset_error(
        (*events, *published_events), (*constraints, *published_edges), published_generations)
    if reason:
        return result(reason)
    return result(None, (tuple(published_generations), tuple(published_events), tuple(published_edges)))
