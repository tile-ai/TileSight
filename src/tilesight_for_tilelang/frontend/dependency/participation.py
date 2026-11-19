"""Ordering-only treatment of frozen S3 participant facts.

A candidate domain bounds possible issuers; it is not an execution count,
barrier contribution, queue owner or proof that a write occurs. These decisions
must never upgrade the source participant fact or establish memory coverage.
"""
from dataclasses import dataclass


def membership_known(domain):
    """Exact physical or symbolic actor membership, separate from activation.

    A proved full-mask election identifies a stable actor without assigning a
    lane number. Candidate bounds/counts alone never establish this property.
    """
    from ..elections import identity
    return not domain.get('joint_guards') and (
        bool(domain.get('exact_membership_when_active')) or identity(domain) is not None)


@dataclass(frozen=True)
class Ordering:
    disposition: str  # emit | absent | unresolved
    assumptions: tuple = ()


def possible_points(event):
    domain = event.participants.value or {}
    points = domain.get('exact_points')
    if points is None:
        candidate = domain.get('candidate_domain') or {}
        if candidate.get('frame') == domain.get('frame'):
            points = candidate.get('exact_points')
    return None if points is None else frozenset(map(tuple, points))


def covers(facts, outer, inner):
    """Definite issuer domain contains every possible issuer of inner.

    This does not assert activation of either event. Callers requiring a
    must-write or a rendezvous must independently establish occurrence.
    """
    a, b = outer.participants.value or {}, inner.participants.value or {}
    if a.get('frame') != b.get('frame'):
        return False
    from ..elections import identity
    selected = identity(a)
    if selected is not None and selected == identity(b):
        return True
    if a.get('full_cta_when_active'):
        return True
    if not a.get('frame') and a.get('exact_membership_when_active') and b.get('exact_membership_when_active'):
        return True
    left, right = a.get('exact_points'), possible_points(inner)
    return left is not None and right is not None and frozenset(map(tuple, left)) >= right


def rendezvous_order(facts, endpoint, protocol):
    """Order a conditional operation against an already validated protocol.

    Adopt its S3 upper bound only when wholly contained in the protocol domain.
    Do not use this for validating the protocol itself or counting arrivals.
    """
    overlap = facts.actor_overlap(endpoint, protocol)
    if overlap is not None:
        return Ordering('emit' if overlap else 'absent')
    a, b = endpoint.participants.value or {}, protocol.participants.value or {}
    if a.get('frame') != b.get('frame'):
        return Ordering('unresolved')
    points, peer = possible_points(endpoint), possible_points(protocol)
    if points == frozenset() or points is not None and peer is not None and not points & peer:
        return Ordering('absent')
    if covers(facts, protocol, endpoint):
        return Ordering('emit', ('participant_upper_bound_for_ordering',))
    return Ordering('unresolved')


def local_order(facts, source, target):
    """Aliasing local accesses can only belong to the same physical thread."""
    a, b = source.participants.value or {}, target.participants.value or {}
    if a.get('frame') != b.get('frame'):
        return Ordering('unresolved')
    overlap = facts.actor_overlap(source, target)
    if overlap is not None:
        return Ordering('emit' if overlap else 'absent')
    x, y = possible_points(source), possible_points(target)
    if x is not None and y is not None and not x & y:
        return Ordering('absent')
    return Ordering('emit', ('conditional_same_thread_local_order',))


def conditional_domain_order(source, target):
    """Model source/iteration order inside one bounded issuer domain.

    Conditional subsets may be different on each execution. Containment of
    their candidate domains admits a conservative scheduling constraint, not
    a proof of cross-thread visibility or a definite write. Independent or
    partially overlapping groups still require protocol evidence.
    """
    a, b = source.participants.value or {}, target.participants.value or {}
    if not a.get('frame') or a.get('frame') != b.get('frame'):
        return Ordering('unresolved')
    x, y = possible_points(source), possible_points(target)
    if x and y and (x <= y or y <= x):
        return Ordering('emit', ('conditional_issuer_domain_order',))
    return Ordering('unresolved')
