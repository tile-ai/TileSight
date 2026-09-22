"""High-level source evidence; neither path policy nor compiled execution facts."""
from dataclasses import dataclass, field


@dataclass(frozen=True)
class HighIRSourceEvidence:
    source_sha256: str
    source_json_sha256: str
    target_arch: str
    target_origin: str
    schema_version: str = field(default="high-ir-source/v1", init=False)
    analysis_layer: str = field(default="high-ir", init=False)
    evidence_scope: str = field(default="source_intent_without_compiled_execution", init=False)

    def __post_init__(self):
        for value in (self.source_sha256, self.source_json_sha256):
            if type(value) is not str or len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
                raise ValueError("high IR source evidence requires SHA256 identities")
        if type(self.target_arch) is not str or not self.target_arch:
            raise ValueError("high IR source evidence requires a model target")
        if self.target_origin not in {"request", "builder", "prim_func", "source_model_default_h200"}:
            raise ValueError("unknown high IR model target origin")
