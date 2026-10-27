"""Relation-specific facts supplied after the caller establishes eligibility.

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
class IssueOccurrence:
    physical_domain_known: bool
    attribution_complete: bool
    coordinate_dependent: bool
    reason: str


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
