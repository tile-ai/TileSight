"""Pure decisions; callers retain geometry, order, state and P1 choices."""
from .contracts import (DependencyDecision, IssueOccurrence, MemoryRelation, ModelAssumption,
                        OccurrenceDecision, PositiveDistance, SourceCertainty)


def validate_distance_policy(mode):
    if mode not in ('diagnose', 'one'):
        raise ValueError('unknown distance policy')


def decide_dependency(facts):
    if isinstance(facts, MemoryRelation):
        precise = facts.geometry_exact and facts.source_definite and facts.target_definite
        return DependencyDecision('emit', 'precise' if precise else 'conservative',
            'memory_exact' if precise else 'memory_possible_overlap' if not facts.geometry_exact
            else 'memory_source_not_proven', facts.reason)
    if isinstance(facts, SourceCertainty):
        return DependencyDecision('emit', 'precise' if facts.definite else 'conservative',
            'source_proven' if facts.definite else 'source_not_proven', facts.reason)
    if isinstance(facts, PositiveDistance):
        validate_distance_policy(facts.mode)
        return DependencyDecision(
            'emit' if facts.mode == 'one' else 'unresolved',
            'conservative' if facts.mode == 'one' else 'unresolved',
            'unknown_positive_distance_one' if facts.mode == 'one' else 'unknown_positive_distance',
            facts.reason, distance=1 if facts.mode == 'one' else None)
    if isinstance(facts, ModelAssumption):
        return DependencyDecision('emit', 'conservative', 'synchronization_event_model', facts.reason)
    if isinstance(facts, IssueOccurrence):
        eligible = facts.physical_domain_known and facts.attribution_complete and not facts.coordinate_dependent
        return DependencyDecision('emit' if eligible else 'unresolved',
            'conservative' if eligible else 'unresolved',
            'issue_occurrence_every_round' if eligible else 'issue_occurrence_unresolved',
            facts.reason)
    raise TypeError('unsupported dependency facts: ' + type(facts).__name__)


def decide_occurrence(source_definite, modeled_occurrence=None):
    """Honor an existing P1/model choice; never choose a branch here.

Occurrence allows geometry-based subtraction, but is not itself a coverage
proof. A false model occurrence must also override source certainty.
"""
    return OccurrenceDecision(
        source_definite if modeled_occurrence is None else modeled_occurrence,
        source_definite, 'source_occurrence' if modeled_occurrence is None else 'adopted_occurrence')
