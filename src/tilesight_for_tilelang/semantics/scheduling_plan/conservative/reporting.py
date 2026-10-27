"""Detached policy provenance shared by consumers of dependency products."""
from collections import Counter

from .contracts import POLICY_VERSION


def recurrence_assumption(decision, *, kind, source, target, source_access, target_access):
    """Retain the established report contract for distance substitutions."""
    if decision.disposition != 'emit' or decision.distance is None:
        raise ValueError('a recurrence assumption requires an emitted distance')
    return dict(kind=kind, source=source, target=target, source_access=source_access,
                target_access=target_access, policy=decision.rule_id,
                distance=decision.distance, reason=decision.reason,
                establishes_coverage=decision.establishes_coverage)


def policy_summary(relations):
    """Counts describe emitted relations, not completeness or unknown semantics."""
    rules = Counter(d.rule_id for edge in relations for d in edge.decisions)
    assumed = sum(any(r[1] == 'conservative' for r in edge.reasons) for edge in relations)
    return dict(policy_version=POLICY_VERSION, exact_relation_count=len(relations) - assumed,
                assumed_relation_count=assumed, decision_rules=dict(sorted(rules.items())),
                unresolved_location='Existing stage diagnostics; not suppressed by emitted assumptions',
                coverage='not_assessed')
