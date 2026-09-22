"""Shared path-selection records; neither compilation nor runtime authorization."""

from dataclasses import asdict, dataclass, fields
from math import isfinite
from collections.abc import Mapping
from typing import Literal

from .codec.json import canonical_json, content_digest, strict_json_loads

AnalysisPath = Literal["middle-ir", "high-ir"]
AnalysisPathPolicy = Literal["auto", "middle-ir", "high-ir"]
PATH_SELECTION_SCHEMA = "tilesight-analysis-path/v1"
PATH_POLICY_VERSION = "middle-first-capability-fallback/v1"

# Producers, not exception messages, assign these codes. Unknowns never opt in.
FALLBACK_CODES_BY_STAGE = (
    ("prepare", frozenset({
        "MIDDLE_LAUNCH_SCOPE_UNSUPPORTED", "MIDDLE_LAUNCH_CONTROL_UNSUPPORTED",
        "MIDDLE_OUTSIDE_EXECUTION_UNSUPPORTED", "MIDDLE_MODULE_UNSUPPORTED",
    })),
    ("semantic", frozenset({"SEMANTIC_CAPABILITY_UNSUPPORTED"})),
    ("native", frozenset({"MIDDLE_TRANSFER_PROOF_UNRESOLVED"})),
)


def allows_high_ir_fallback(stage: str, reason_code: str | None) -> bool:
    """Return the versioned policy decision for an already classified failure."""
    return any(stage == owner and reason_code in codes
               for owner, codes in FALLBACK_CODES_BY_STAGE)


def _text(value, name, *, empty=False):
    if type(value) is not str or (not value and not empty):
        raise ValueError(f"{name} must be a string" + ("" if empty else " with content"))


def _digest(value, name):
    if (type(value) is not str or len(value) != 64
            or any(c not in "0123456789abcdef" for c in value)):
        raise ValueError(f"{name} must be a lowercase SHA256 digest")


def _number(value, name, *, positive=False):
    if (type(value) not in (int, float) or not isfinite(value)
            or (value <= 0 if positive else value < 0)):
        raise ValueError(f"invalid {name}")


@dataclass(frozen=True)
class AnalysisPathAttempt:
    """One completed attempt, with actual native latency only on success."""

    path: AnalysisPath
    status: Literal["complete", "unsupported", "error", "timeout"]
    stage: Literal["prepare", "semantic", "native"]
    reason_code: str | None = None
    reason: str = ""
    wall_seconds: float = 0.0
    artifact_digest: str | None = None
    kernel_body_s: float | None = None

    def __post_init__(self):
        if self.path not in ("middle-ir", "high-ir"):
            raise ValueError("invalid attempt path")
        if self.status not in ("complete", "unsupported", "error", "timeout"):
            raise ValueError("invalid attempt status")
        if self.stage not in ("prepare", "semantic", "native"):
            raise ValueError("invalid attempt stage")
        _text(self.reason, "reason", empty=True)
        _number(self.wall_seconds, "wall_seconds")
        if self.artifact_digest is not None:
            _digest(self.artifact_digest, "artifact_digest")
        if self.status == "complete":
            if self.stage != "native" or self.reason_code is not None:
                raise ValueError("success requires native completion without failure code")
            _number(self.kernel_body_s, "kernel_body_s", positive=True)
        else:
            _text(self.reason_code, "reason_code")
            if self.kernel_body_s is not None:
                raise ValueError("failed attempt cannot publish kernel latency")

    @property
    def permits_fallback(self):
        return (self.path == "middle-ir" and self.status == "unsupported"
                and allows_high_ir_fallback(self.stage, self.reason_code))


@dataclass(frozen=True)
class AnalysisPathSelection:
    """Final selection or terminal failure; not a live prepared-model token.

    Attempts and elapsed time belong to audit identity. Stable model identity
    names the selected facts instead, so a replay does not invalidate caches.
    """

    requested_path: AnalysisPathPolicy
    selected_path: AnalysisPath | None
    attempts: tuple[AnalysisPathAttempt, ...]
    selected_semantic_digest: str | None = None
    selected_analysis_digest: str | None = None
    evidence_sources: tuple[str, ...] = ()
    assumptions: tuple[str, ...] = ()
    runtime_eligibility: Literal["eligible", "not_eligible"] = "not_eligible"
    policy_version: str = PATH_POLICY_VERSION
    schema_version: str = PATH_SELECTION_SCHEMA

    def __post_init__(self):
        if self.schema_version != PATH_SELECTION_SCHEMA or self.policy_version != PATH_POLICY_VERSION:
            raise ValueError("unsupported analysis path schema/policy")
        if self.requested_path not in ("auto", "middle-ir", "high-ir"):
            raise ValueError("invalid requested path")
        if type(self.attempts) is not tuple or not 1 <= len(self.attempts) <= 2:
            raise ValueError("selection requires one or two immutable attempts")
        if any(not isinstance(a, AnalysisPathAttempt) for a in self.attempts):
            raise ValueError("selection requires typed attempts")
        paths = tuple(a.path for a in self.attempts)
        if self.requested_path == "auto":
            if paths not in (("middle-ir",), ("middle-ir", "high-ir")):
                raise ValueError("auto must attempt middle before high")
            if len(paths) == 2 and not self.attempts[0].permits_fallback:
                raise ValueError("first attempt does not authorize fallback")
        elif paths != (self.requested_path,):
            raise ValueError("explicit path cannot switch analysis layers")
        completed = tuple(a for a in self.attempts if a.status == "complete")
        if self.selected_path is None:
            if completed or self.selected_semantic_digest is not None or self.selected_analysis_digest is not None:
                raise ValueError("failed selection cannot carry selected facts")
            if self.runtime_eligibility != "not_eligible":
                raise ValueError("failed selection cannot authorize runtime use")
        else:
            if len(completed) != 1 or completed[0] != self.attempts[-1] or completed[0].path != self.selected_path:
                raise ValueError("selected path must match the only completed final attempt")
            _digest(self.selected_semantic_digest, "selected_semantic_digest")
            _digest(self.selected_analysis_digest, "selected_analysis_digest")
        if self.runtime_eligibility not in ("eligible", "not_eligible"):
            raise ValueError("invalid runtime eligibility")
        for name in ("evidence_sources", "assumptions"):
            values = getattr(self, name)
            if type(values) is not tuple:
                raise ValueError(f"{name} must be an immutable tuple")
            for value in values:
                _text(value, name)

    def payload(self):
        return strict_json_loads(canonical_json(asdict(self)))

    def canonical(self):
        return canonical_json(self.payload())

    def audit_digest(self):
        return content_digest(self.payload())

    def model_identity(self):
        """Stable selected-model projection, never an execution identity."""
        return {
            "schema_version": self.schema_version,
            "selected_path": self.selected_path,
            "selected_semantic_digest": self.selected_semantic_digest,
            "selected_analysis_digest": self.selected_analysis_digest,
            "evidence_sources": self.evidence_sources,
            "assumptions": self.assumptions,
        }

    @classmethod
    def from_payload(cls, value):
        if not isinstance(value, Mapping) or set(value) != {f.name for f in fields(cls)}:
            raise ValueError("invalid analysis path fields")
        data = dict(value)
        if type(data["attempts"]) not in (list, tuple):
            raise ValueError("attempts must be a sequence")
        attempts = []
        for item in data["attempts"]:
            if not isinstance(item, Mapping) or set(item) != {f.name for f in fields(AnalysisPathAttempt)}:
                raise ValueError("invalid attempt fields")
            attempts.append(AnalysisPathAttempt(**item))
        data["attempts"] = tuple(attempts)
        for name in ("evidence_sources", "assumptions"):
            if type(data[name]) not in (list, tuple):
                raise ValueError(f"{name} must be a sequence")
            data[name] = tuple(data[name])
        return cls(**data)

    @classmethod
    def from_json(cls, text):
        return cls.from_payload(strict_json_loads(text))
