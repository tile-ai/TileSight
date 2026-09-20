"""Finite CTA execution classes, separate from Work/cache cost equivalence."""

from dataclasses import dataclass

Coordinates = tuple[tuple[str, int], ...]


@dataclass(frozen=True)
class CTAPhaseWorkProof:
    """One reusable source phase's quantities and actual participant identity."""

    phase_id: str
    quantity_expression_ids: tuple[str, ...]
    proof_method: str
    quantity_signature_digest: str
    participant_signature_digest: str
    checked_occurrences: int


@dataclass(frozen=True)
class CTAControlSelection:
    control_id: str
    iteration_coordinates: Coordinates
    taken: bool
    selected_region_id: str | None


@dataclass(frozen=True)
class CTAExecutionGroup:
    id: str
    representative_coordinates: Coordinates
    member_coordinates: tuple[Coordinates, ...]
    member_count: int
    execution_signature: str
    control_selections: tuple[CTAControlSelection, ...]
    # Each fragment references the complete subtree of this source identity.
    program_fragments: tuple[tuple[str, Coordinates, str], ...]
    control_selection_counts: tuple[tuple[str, int, int], ...]


@dataclass(frozen=True)
class SourceExecutionPartition:
    semantic_digest: str
    schedule_digest: str
    context_digest: str
    grid_digest: str
    grid_axis_domains: tuple[tuple[str, int, int], ...]
    cta_count: int
    groups: tuple[CTAExecutionGroup, ...]
    coverage_status: str
    status: str
    unresolved: tuple[str, ...]
    block_dependent_control_ids: tuple[str, ...]
    constant_time_axis_bounds: tuple[tuple[str, int, int], ...]
    state_update_access_ids: tuple[str, ...]
    block_dependent_work_expression_ids: tuple[str, ...]
    block_dependent_address_expression_ids: tuple[str, ...]
    work_context_status: str
    work_context_unresolved: tuple[str, ...] = ()
    cache_context_status: str = "not_proved"
    scope: str = (
        "same selected complete source subprograms and time coordinates within each class; "
        "same critical scalar initialization/update program, with false branches skipped "
        "and state retained across loops; representative synchronization still required"
    )
    work_context_scope: str = (
        "declared per-occurrence quantity dependencies only; operation support, concrete "
        "Work and static cache/service context must be proved separately"
    )
    statistics: tuple[tuple[str, int], ...] = ()
    externally_iterated_axis_ids: tuple[str, ...] = ()
    execution_plan_digests: tuple[tuple[Coordinates, str], ...] = ()
    phase_work_proofs: tuple[CTAPhaseWorkProof, ...] = ()
