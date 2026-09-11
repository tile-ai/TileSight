"""Pure data describing operation-local expression reuse."""

from dataclasses import dataclass


@dataclass(frozen=True)
class ComputeExpressionGraph:
    """Original owned nodes mapped to deterministic representative IDs."""

    operation_id: str
    occurrence_to_representative: tuple[tuple[str, str], ...]
    policy: str = "operation_local_pure_reuse_v1"

    @property
    def representatives(self):
        return frozenset(target for _, target in self.occurrence_to_representative)
