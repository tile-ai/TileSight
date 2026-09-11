"""Input-value selection evidence; no value evaluator."""
from dataclasses import asdict, dataclass
from typing import Any

@dataclass(frozen=True)
class QuantityResolution:
    fact_id: str
    field: str
    region_id: str
    expression_id: str | None
    original_value: Any
    selected_value: Any
    selection_policy: str
    lower: int | float | None = None
    upper: int | float | None = None
    evidence_ids: tuple[str, ...] = ()
    input_ids: tuple[str, ...] = ()


@dataclass(frozen=True)
class WorkloadValueAnalysis:
    schema_version: str
    original_digest: str
    model_digest: str
    inputs: tuple[dict[str, Any], ...]
    resolutions: tuple[QuantityResolution, ...]
    assumptions: tuple[str, ...]

    def payload(self):
        return asdict(self)

