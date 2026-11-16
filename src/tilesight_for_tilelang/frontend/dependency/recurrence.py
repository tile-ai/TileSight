"""S6-C closure shifts expressions, never expands the main loop."""
from .facts import integer
from .solve import solve_round, finish, require
from .memory_closure import close_memory
from .participation import rendezvous_order


def solve_loop(facts, region):
    edges, memory, last = solve_round(facts, region)
    extent = integer(region.axis['extent'].value) if region.axis else None
    if extent is None:
        require(region, 'loop_extent_unresolved', region.source_node_ref)
    elif extent > 1:
        close_memory(facts, region, memory, edges, extent)
        for actor, tail in last.items():
            head = next((e.event_id for e in region.events.values() if facts.actor_key(e) == actor), None)
            if head:
                edges.add(tail, head, 'iteration_issue_order', event='start', distance=1)
        for tail in region.boundary['implicit_state_exits']:
            for head, event in region.events.items():
                if facts.m.operations[event.operation_ref].semantics.get('implicit_state'):
                    overlap = facts.actor_overlap(region.events[tail], event)
                    if overlap is True:
                        edges.add(tail, head, 'implicit_state', distance=1)
                    elif overlap is None:
                        require(region, 'implicit_state_participation_unresolved', head)
        for release in (*region.boundary['async_protocol']['release_events'], *region.boundary['barrier_releases']):
            reason = 'barrier_release' if release in region.boundary['barrier_releases'] else 'async_wait_release'
            visited = set()
            for head, event in region.events.items():
                actor = facts.actor_key(event)
                order = rendezvous_order(facts, event, region.events[release])
                if actor not in visited and order.disposition == 'emit':
                    edges.add(release, head, reason, distance=1, assumptions=order.assumptions)
                    visited.add(actor)
                elif actor not in visited and order.disposition == 'unresolved':
                    require(region, reason + '_participation_unresolved', head)
    finish(region, edges)
