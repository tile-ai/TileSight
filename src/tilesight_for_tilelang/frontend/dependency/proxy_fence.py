"""Shared proxy-fence ordering policy, common to ordinary and WS solvers."""


def phase(facts, fence, peer, *, before):
    """Return the ordered source phase, without completing asynchronous work."""
    if not facts.actor_covers(fence, peer):
        return None
    if not any((a.scope == 'shared' or a.scope.startswith('shared.'))
               and a.scope != 'shared.barrier' for a in peer.accesses):
        return None
    return 'start' if before and peer.completion not in ('synchronous', 'immediate') else 'done'
