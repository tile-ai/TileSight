"""Relation-specific facts for directed candidates, including unknown facts.

Endpoint/access/scope identities stay on the owning relation or finding. Keeping
these facts separate prevents memory decisions from requiring issuer proofs.
"""
from dataclasses import dataclass


POLICY_VERSION = 'dependency-approximation/v1'


@dataclass(frozen=True)
class MemoryRelation:
    geometry_exact: bool
    source_definite: bool
    target_definite: bool
    reason: str = ''


@dataclass(frozen=True)
class SourceCertainty:
    definite: bool
    reason: str


@dataclass(frozen=True)
class PositiveDistance:
    reason: str
    mode: str = 'diagnose'  # diagnose | one; eligibility is established by caller


@dataclass(frozen=True)
class ModelAssumption:
    reason: str  # Existing event model, not an unknown-fact fallback.


@dataclass(frozen=True)
class IssueRelation:
    source_domain: object
    target_domain: object
    stable_domains: bool = True
    occurrence_certain: bool = True
    reason: str = ''


@dataclass(frozen=True)
class AccessModel:
    effects_supported: bool
    reasons: tuple = ()


@dataclass(frozen=True)
class ParticipantOrdering:
    """One directed ordering query; never an arrival/count or lane query."""
    source: str
    target: str
    distance: int
    purpose: str  # release | memory_before_rendezvous
    domain: object
    protocol_domain: object
    protocol_kind: str
    ordinary_supported: bool


@dataclass(frozen=True)
class NormalizedOrdering:
    query: ParticipantOrdering
    modeled_bounds: tuple | None
    decision: 'DependencyDecision'


@dataclass(frozen=True)
class Treatment:
    subject: str
    purpose: str
    disposition: str  # precise | assumed | unresolved | inactive
    rule_id: str
    reasons: tuple = ()
    output_refs: tuple = ()


@dataclass(frozen=True)
class DependencyDecision:
    disposition: str  # emit | unresolved
    interpretation: str  # precise | conservative | unresolved
    rule_id: str
    reason: str
    distance: int | None = None
    establishes_coverage: bool = False
    policy_version: str = POLICY_VERSION


@dataclass(frozen=True)
class OccurrenceDecision:
    occurs: bool
    source_definite: bool
    rule_id: str
