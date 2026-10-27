"""Pure decisions; callers retain geometry, order, state and P1 choices."""
from .contracts import (AccessModel, DependencyDecision, IssueRelation, MemoryRelation, ModelAssumption,
                        NormalizedOrdering, OccurrenceDecision, ParticipantOrdering,
                        PositiveDistance, SourceCertainty, Treatment)


def validate_distance_policy(mode):
    if mode not in ('diagnose', 'one'):
        raise ValueError('unknown distance policy')


def normalize_participant_ordering(facts: ParticipantOrdering):
    """Model missing membership for ordering, then use the usual domain test.

The modeled box belongs only to this query. No ParticipantDomain is made exact
and the result cannot establish actual barrier arrivals or memory coverage.
"""
    if facts.purpose not in ('release', 'memory_before_rendezvous'):
        raise ValueError('unsupported participant ordering purpose')
    a, b = facts.domain, facts.protocol_domain

    def result(disposition, rule, reason='', bounds=None, conservative=False):
        interpretation = ('unresolved' if disposition == 'unresolved' else
                          'conservative' if conservative else 'precise')
        return NormalizedOrdering(facts, bounds, DependencyDecision(
            disposition, interpretation, rule, reason, distance=facts.distance))

    if a.reliable and (a.empty or a.box is not None and
                       any(lo >= hi for lo, hi in a.box.bounds)):
        return result('absent', 'participant_inactive')
    if not (a.reliable and a.box is not None and b.reliable and b.definite and b.box is not None):
        return result('unresolved', 'participant_ordering_unresolved',
                      'protocol_access_participants_unresolved')
    if a.frame != b.frame or len(a.box.bounds) != len(b.box.bounds):
        return result('unresolved', 'participant_ordering_unresolved',
                      'protocol_domain_comparison_unresolved')
    bounds, barrier = a.box.bounds, b.box.bounds
    if not all(max(x, c) < min(y, d) for (x, y), (c, d) in zip(bounds, barrier)):
        return result('absent', 'participant_disjoint', bounds=bounds)

    contained = all(c <= x and y <= d for (x, y), (c, d) in zip(bounds, barrier))
    assumed = not a.definite
    if assumed and not (facts.protocol_kind == 'named_barrier' and
                        facts.ordinary_supported and contained):
        return result('unresolved', 'participant_ordering_unresolved',
                      'protocol_access_participants_unresolved')

    # Exact and adopted ordering domains now share the same relation rule.
    if assumed or not contained:
        return result('emit', 'synchronization_event_model',
                      'whole_endpoint_for_overlapping_participant_subset',
                      bounds=bounds, conservative=True)
    return result('emit', 'participant_ordering_exact', bounds=bounds)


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
    if isinstance(facts, IssueRelation):
        from ...dependency_pass.geometry import intersection
        a, b = facts.source_domain, facts.target_domain
        comparable = (facts.stable_domains and a.frame == b.frame and
                      a.box is not None and b.box is not None and len(a.box.bounds) == len(b.box.bounds))
        if comparable and intersection(a.box, b.box) is None:
            return DependencyDecision('absent', 'precise', 'issue_disjoint_domains', facts.reason)
        precise = (comparable and facts.occurrence_certain and a.definite and b.definite
                   and a.source_definite and b.source_definite)
        return DependencyDecision('emit', 'precise' if precise else 'conservative',
            'issue_known_order' if precise else 'issue_possible_participation', facts.reason)
    if isinstance(facts, AccessModel):
        return DependencyDecision('emit' if facts.effects_supported else 'unresolved',
            ('conservative' if facts.reasons else 'precise') if facts.effects_supported else 'unresolved',
            ('memory_possible_region' if facts.reasons else 'memory_region') if facts.effects_supported
            else 'memory_effect_uninterpreted', '; '.join(facts.reasons))
    raise TypeError('unsupported dependency facts: ' + type(facts).__name__)


def decide_occurrence(source_definite, modeled_occurrence=None):
    """Honor an existing P1/model choice; never choose a branch here.

Occurrence allows geometry-based subtraction, but is not itself a coverage
proof. A false model occurrence must also override source certainty.
"""
    return OccurrenceDecision(
        source_definite if modeled_occurrence is None else modeled_occurrence,
        source_definite, 'source_occurrence' if modeled_occurrence is None else 'adopted_occurrence')


def access_treatment(subject, reasons, effects_supported, *, active=True, has_effects=True):
    decision = decide_dependency(AccessModel(effects_supported, tuple(sorted(reasons))))
    disposition = ('unresolved' if decision.disposition == 'unresolved' else
                   'assumed' if decision.interpretation == 'conservative' else 'precise')
    if effects_supported and (not active or not has_effects):
        disposition = 'inactive'
    return Treatment(subject, 'memory_access', disposition, decision.rule_id, tuple(sorted(reasons)),
                     (subject,) if effects_supported and active and has_effects else ())


def adopt_iteration_upper_bound(subject, bound):
    """Select an upstream cap without changing the source expression or work."""
    if bound is None or type(bound.upper) is not int or bound.upper < 0:
        return None, None
    return bound.upper, Treatment(subject, 'iteration_count', 'assumed', 'finite_iteration_upper_bound',
        (bound.query_ref, 'selected upper bound ' + str(bound.upper), *bound.rules), (subject,))
