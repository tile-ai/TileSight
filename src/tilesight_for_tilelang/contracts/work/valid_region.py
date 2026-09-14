"""Source-level typed-copy payload, distinct from requested/local tile work."""
from dataclasses import dataclass


@dataclass(frozen=True)
class CopyValidRegion:
    access_id: str
    operation_id: str
    buffer_id: str
    region_id: str
    expression_ids: tuple[str, ...]
    requested_bytes: int
    valid_bytes: int | None
    used_bytes: int
    status: str
    reason: str
    multiplier: int = 1
    unit: str = "bytes_per_copy_occurrence"

    def __post_init__(self):
        object.__setattr__(self, "expression_ids", tuple(self.expression_ids))
        for value in (self.requested_bytes, self.used_bytes, self.multiplier):
            if type(value) is not int or value < 0:
                raise ValueError("copy payload and multiplier must be nonnegative integers")
        if self.status not in {"exact", "approximate"}:
            raise ValueError("unknown copy valid-region status")
        if self.unit != "bytes_per_copy_occurrence":
            raise ValueError("unknown copy valid-region unit")
        if self.status == "exact":
            if type(self.valid_bytes) is not int or not 0 <= self.valid_bytes <= self.requested_bytes:
                raise ValueError("invalid exact copy payload")
            if self.used_bytes != self.valid_bytes:
                raise ValueError("exact copy must use its valid payload")
        elif self.valid_bytes is not None or self.used_bytes != self.requested_bytes:
            raise ValueError("approximate copy must retain requested payload")

    def explanation(self):
        return (f"{self.access_id}: copy valid region {self.status}; "
                f"requested={self.requested_bytes}, valid={self.valid_bytes}, "
                f"used={self.used_bytes} B/copy; Work multiplier={self.multiplier}; {self.reason}")
