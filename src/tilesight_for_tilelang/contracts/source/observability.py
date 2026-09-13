"""Architecture-independent, serializable decisions about chargeable Work."""

from dataclasses import asdict, dataclass
from typing import Literal


@dataclass(frozen=True)
class OperationObservability:
    """Original facts are retained even when their local result is unused."""

    semantic_operation_id: str
    disposition: Literal["retained", "unused_local_work", "unused_pure_definition"]
    access_ids: tuple[str, ...]
    buffer_ids: tuple[str, ...]
    reason: str


@dataclass(frozen=True)
class WorkObservability:
    """One immutable selection consumed by Work and its public explanation."""

    operations: tuple[OperationObservability, ...]
    blocked_reason: str | None = None
    schema_version: str = "source-work-observability/v1"
    assumptions: tuple[str, ...] = (
        "Source memory accesses are valid and nonvolatile unless explicitly marked otherwise.",
        "Unused private storage work is assumed removable; no compiled-code elimination is claimed.",
        "Buffer-level propagation retains all writes when any observable read exists.",
    )

    @property
    def excluded_operation_ids(self) -> frozenset[str]:
        return frozenset(
            o.semantic_operation_id
            for o in self.operations
            if o.disposition != "retained"
        )

    def payload(self):
        import json

        return json.loads(json.dumps(asdict(self)))
