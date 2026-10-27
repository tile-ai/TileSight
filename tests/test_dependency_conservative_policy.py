"""Central policy preserves relation semantics and separates assumptions from kills."""
from dataclasses import replace

import pytest

from tilesight_for_tilelang.semantics.dependency_pass.relative import Affine, IntervalMap, SymbolicRegion
from tilesight_for_tilelang.semantics.scheduling_plan.conservative.contracts import (
    IssueRelation, MemoryRelation, ModelAssumption, PositiveDistance, SourceCertainty)
from tilesight_for_tilelang.semantics.scheduling_plan.conservative.policy import (
    decide_dependency, decide_occurrence)
from tilesight_for_tilelang.semantics.scheduling_plan.conservative.reporting import policy_summary
from tilesight_for_tilelang.semantics.scheduling_plan.pipeline_state import EventEdges, ForwardMemoryState, MemoryUse
from tilesight_for_tilelang.semantics.scheduling_plan.pipeline_recurrence import close_memory_recurrence


def use(start=0, *, modeled=None, definite=True, extent=4):
    region = SymbolicRegion('S', 'S', (IntervalMap(Affine((), start), extent),), frame_basis='test')
    return MemoryUse(region, f'access:{start}:{extent}', definite, modeled)


def test_unknown_overlap_emits_without_issuer_and_does_not_kill():
    state = ForwardMemoryState()
    old = use()
    unknown = replace(use(), region=replace(old.region, frame_basis=''))
    state.process('old', writes=(old,))
    state.process('new', writes=(unknown,))
    state.process('read', reads=(old,))
    edges = state.edges.snapshot()
    assert {e.source for e in edges if e.target == 'read'} == {'old', 'new'}
    edge = next(e for e in edges if e.source == 'old' and e.target == 'new')
    assert edge.reasons[0][1] == 'conservative'
    assert edge.decisions[0].rule_id == 'memory_possible_overlap'
    assert not edge.decisions[0].establishes_coverage
    assert state.snapshot().findings


def test_adopted_write_kills_only_covered_region_with_uncertain_source():
    state = ForwardMemoryState()
    state.process('old', writes=(use(),))
    state.process('new', writes=(use(modeled=True, definite=False, extent=2),))
    state.process('read', reads=(use(),))
    assert {e.source for e in state.edges.snapshot() if e.target == 'read'} == {'old', 'new'}
    old = next(r for r in state.snapshot().outgoing_writes if r.endpoint == 'old')
    assert old.use.region.dimensions[0].extent == 2
    edge = next(e for e in state.edges.snapshot() if e.source == 'new' and e.target == 'read')
    assert edge.reasons[0][1] == 'conservative'


def test_read_only_unknown_addresses_do_not_manufacture_dependencies():
    state = ForwardMemoryState()
    unknown = replace(use(), region=replace(use().region, storage=None, frame_basis=''))
    state.process('read1', reads=(unknown,))
    state.process('read2', reads=(unknown,))
    assert state.edges.snapshot() == ()


def test_optional_write_is_not_reported_as_an_adopted_occurrence():
    state = ForwardMemoryState()
    state.process('old', writes=(use(),))
    state.process('optional', writes=(use(definite=False, modeled=False),))
    state.process('read', reads=(use(),))
    edges = state.edges.snapshot()
    assert {e.source for e in edges if e.target == 'read'} == {'old', 'optional'}
    edge = next(e for e in edges if e.source == 'optional' and e.target == 'read')
    assert edge.decisions[0].rule_id == 'memory_source_not_proven'


@pytest.mark.parametrize('source,model,expected', [
    (True, None, True), (False, None, False), (False, True, True), (True, False, False)])
def test_occurrence_does_not_replace_source_certainty(source, model, expected):
    result = decide_occurrence(source, model)
    assert result.occurs is expected and result.source_definite is source


def test_distance_modes_and_existing_assumption_contract():
    state = ForwardMemoryState()
    unknown = replace(use(), region=replace(use().region, frame_basis=''))
    state.process('write', writes=(unknown,))
    state.process('read', reads=(unknown,))
    strict = close_memory_recurrence(state.snapshot(), 'k', trip_count=4)
    assumed = close_memory_recurrence(state.snapshot(), 'k', trip_count=4, unknown_distance_policy='one')
    assert strict.findings and not strict.assumptions
    assert assumed.assumptions and not assumed.findings
    assert all(a['distance'] == 1 and not a['establishes_coverage'] for a in assumed.assumptions)
    assert all(e.decisions[0].rule_id == 'unknown_positive_distance_one' for e in assumed.relations)
    assert assumed.remainders == strict.remainders


@pytest.mark.parametrize('trips', [0, 1])
def test_empty_cyclic_domain_never_requests_distance_substitution(trips):
    state = ForwardMemoryState()
    state.process('write', writes=(use(),))
    result = close_memory_recurrence(state.snapshot(), 'k', trip_count=trips, unknown_distance_policy='one')
    assert not result.relations and not result.assumptions


def test_multiple_causes_preserve_edge_identity_and_extend_metadata():
    edges = EventEdges()
    memory = decide_dependency(MemoryRelation(False, True, True, 'unknown coordinates'))
    model = decide_dependency(ModelAssumption('existing sync model'))
    for _ in range(2):
        edges.add('a', 'b', kind='RAW', evidence='access-a -> access-b', decision=memory)
        edges.add('a', 'b', kind='synchronization', evidence='sync', decision=model)
    copied = EventEdges()
    copied.extend(edges.snapshot())
    assert copied.snapshot() == edges.snapshot()
    edge, = copied.snapshot()
    assert len(edge.reasons) == len(edge.decisions) == 2
    assert policy_summary(copied.snapshot())['assumed_relation_count'] == 1
    assert {d.rule_id for d in edge.decisions} == {'memory_possible_overlap', 'synchronization_event_model'}


def test_unsupported_facts_and_unresolved_decisions_do_not_emit():
    with pytest.raises(TypeError):
        decide_dependency(object())
    with pytest.raises(ValueError):
        decide_dependency(PositiveDistance('unknown', 'invalid'))
    with pytest.raises(ValueError):
        EventEdges().add('a', 'b', kind='RAW', decision=decide_dependency(PositiveDistance('unknown')))
    assert decide_dependency(SourceCertainty(False, 'optional issuer')).interpretation == 'conservative'


@pytest.mark.parametrize('known,stable,certain,precise', [
    (True, True, True, True), (False, True, True, False),
    (True, False, True, False), (True, True, False, False)])
def test_issue_unknowns_are_policy_inputs_not_admission(known, stable, certain, precise):
    from tilesight_for_tilelang.semantics.scheduling_plan.pipeline_participants import ParticipantDomain
    from tilesight_for_tilelang.semantics.dependency_pass.geometry import Box
    d = ParticipantDomain(('tx',), Box(((0, 32),)) if known else None, True, True)
    decision = decide_dependency(IssueRelation(d, d, stable, certain, 'unknown occurrence or domain'))
    assert decision.disposition == 'emit'
    assert (decision.interpretation == 'precise') == precise
    assert not decision.establishes_coverage
