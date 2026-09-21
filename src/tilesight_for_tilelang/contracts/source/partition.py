"""Parameterized selector and actor partition proof records."""
from __future__ import annotations
from dataclasses import asdict, dataclass
from typing import Any, Literal
from .. import content_digest

@dataclass(frozen=True)
class SelectorCandidateCount:
    occurrence_id: str
    selector_binding: tuple[tuple[str, int], ...]
    selected_iteration_count: int
    evidence_ids: tuple[str, ...]


@dataclass(frozen=True)
class ParameterizedSelectorProof:
    proof_id: str
    control_fact_id: str
    source_template_region_id: str
    candidate_axis_id: str
    candidate_domain_start: int
    candidate_domain_extent: int
    selector_expr_id: str
    normalized_template_digest: str
    slot_family_buffer_ids: tuple[str, ...]
    source_template_operation_ids: tuple[str, ...]
    source_template_access_ids: tuple[str, ...]
    candidate_counts: tuple[SelectorCandidateCount, ...]
    total_selected_iteration_count: int
    periodic_loop_id: str
    periodic_region_id: str
    periodic_iterations: int
    stages: int
    state_carry_id: str
    evidence_ids: tuple[str, ...]

    def digest(self) -> str:
        return content_digest(asdict(self))


@dataclass(frozen=True)
class WarpSpecializedActorPartition:
    """One actor-owned fragment; equal actor keys share an ordered execution state."""
    actor_key: str
    control_fact_id: str
    region_id: str
    side: Literal["true", "false"]
    role: Literal["producer", "consumer", "mixed", "generic"]
    evidence_ids: tuple[str, ...]

