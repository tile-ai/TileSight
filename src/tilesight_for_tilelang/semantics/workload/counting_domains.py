"""Common participant-domain checks for logical workload counting."""
from dataclasses import dataclass


@dataclass(frozen=True)
class CountingDomainResolution:
    domain: object = None
    issues: tuple = ()


def participant_domain_key(domain):
    """Return the exact comparable identity of a participant domain."""
    if (domain is None or not domain.exact_membership or not getattr(domain, 'reliable', True)
            or getattr(domain, 'empty', False) or domain.box is None
            or any(hi <= lo for lo, hi in domain.box.bounds)):
        return None
    return (getattr(domain, 'frame', ()), domain.box.bounds)


def resolve_logical_counting_domain(node, logical_axes, structure_nodes):
    """Prove that one participant domain owns the complete logical iteration."""
    actual = participant_domain_key(node.context.participants)
    if actual is None:
        return CountingDomainResolution(issues=('logical_participant_membership_unresolved',))
    missing, mismatch = False, False
    for axis in logical_axes:
        entries = [candidate for candidate in structure_nodes
                   if getattr(candidate, 'loop', None) is axis
                   and node.occurrence[:len(candidate.occurrence)] == candidate.occurrence]
        if not entries:
            missing = True
        elif any(participant_domain_key(entry.context.participants) != actual for entry in entries):
            mismatch = True
    issues = (() if not missing else ('logical_loop_entry_missing',)) + (
              () if not mismatch else ('logical_loop_participant_mismatch',))
    return (CountingDomainResolution(node.context.participants)
            if not issues else CountingDomainResolution(issues=issues))
