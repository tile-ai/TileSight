"""Logical workload counting is structural, not authorized by WS ownership."""
from types import SimpleNamespace as NS

from tilesight_for_tilelang.semantics.dependency_pass.geometry import Box
from tilesight_for_tilelang.semantics.participant_domains import ParticipantDomain
from tilesight_for_tilelang.semantics.workload.counting_domains import (
    participant_domain_key,
    resolve_logical_counting_domain,
)


def domain(lo, hi, *, reliable=True, exact=True):
    return ParticipantDomain(('threadIdx.x',), Box(((lo, hi),)), exact, False,
                             reliable=reliable)


def nodes(entry_domain, operation_domain):
    axis = NS(execution='parallel_element', extent=NS(value=16))
    entry = NS(occurrence=(0,), loop=axis, context=NS(participants=entry_domain))
    operation = NS(occurrence=(0, 0), loop=None, context=NS(participants=operation_domain))
    return axis, entry, operation


def test_partial_threads_surrounding_logical_loop_resolve_one_domain():
    subset = domain(0, 32)
    axis, entry, operation = nodes(subset, subset)
    result = resolve_logical_counting_domain(operation, (axis,), (entry, operation))
    assert result.domain == subset
    assert not result.issues
    assert participant_domain_key(result.domain) == (('threadIdx.x',), ((0, 32),))


def test_narrow_thread_branch_inside_logical_loop_remains_unresolved():
    axis, entry, operation = nodes(domain(0, 256), domain(0, 32))
    result = resolve_logical_counting_domain(operation, (axis,), (entry, operation))
    assert result.domain is None
    assert result.issues == ('logical_loop_participant_mismatch',)


def test_missing_loop_entry_has_a_specific_reason():
    subset = domain(0, 32)
    axis, _, operation = nodes(subset, subset)
    result = resolve_logical_counting_domain(operation, (axis,), (operation,))
    assert result.domain is None
    assert result.issues == ('logical_loop_entry_missing',)


def test_inexact_participant_membership_has_a_specific_reason():
    uncertain = domain(0, 32, exact=False)
    axis, entry, operation = nodes(uncertain, uncertain)
    result = resolve_logical_counting_domain(operation, (axis,), (entry, operation))
    assert result.domain is None
    assert result.issues == ('logical_participant_membership_unresolved',)


def test_unreliable_participant_membership_has_a_specific_reason():
    uncertain = domain(0, 32, reliable=False)
    axis, entry, operation = nodes(uncertain, uncertain)
    result = resolve_logical_counting_domain(operation, (axis,), (entry, operation))
    assert result.domain is None
    assert result.issues == ('logical_participant_membership_unresolved',)
