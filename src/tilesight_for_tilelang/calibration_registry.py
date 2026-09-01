"""Manifest-backed primitive calibration packs with exact matching."""

from __future__ import annotations

import json
import os
import re
import sys
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from .contracts import content_digest

if TYPE_CHECKING:
    from .workload_models.contracts import (
        CalibrationApplicability,
        CompatibilityConstraints,
        WorkloadExecutionKey,
    )


@dataclass(frozen=True)
class CalibrationManifestEntry:
    entry_id: str
    primitive: str
    key: Mapping[str, Any]
    payload: Mapping[str, Any]
    payload_digest: str
    validity: Mapping[str, Any]
    interpolation: Mapping[str, Any] | None = None
    component_schema: str | None = None
    calibration_schema: str | None = None
    applicability: CalibrationApplicability | None = None
    projection: Mapping[str, Any] | None = None

    def __post_init__(self) -> None:
        from .workload_models.contracts import FrozenJsonMap

        for name in ("key", "payload", "validity", "interpolation", "projection"):
            value = getattr(self, name)
            object.__setattr__(
                self, name, None if value is None else FrozenJsonMap(value)
            )
        if content_digest(self.payload) != self.payload_digest:
            raise ValueError(
                f"calibration payload digest mismatch for {self.entry_id}"
            )


@dataclass(frozen=True)
class CalibrationManifest:
    schema_version: str
    pack_id: str
    gpu_profile: str
    target_arch: str
    manifest_digest: str
    entries: tuple[CalibrationManifestEntry, ...]
    source_path: str
    replaces: tuple[str, ...] = ()
    compatibility: Mapping[str, Any] | None = None

    def __post_init__(self) -> None:
        from .workload_models.contracts import FrozenJsonMap

        entries = tuple(self.entries)
        if any(type(item) is not CalibrationManifestEntry for item in entries):
            raise TypeError("calibration manifest entries must be typed")
        if len({item.entry_id for item in entries}) != len(entries):
            raise ValueError("calibration manifest entry ids must be unique")
        object.__setattr__(self, "entries", entries)
        object.__setattr__(self, "replaces", tuple(self.replaces))
        object.__setattr__(
            self,
            "compatibility",
            None
            if self.compatibility is None
            else FrozenJsonMap(self.compatibility),
        )


@dataclass(frozen=True)
class CalibrationMatch:
    status: Literal["exact", "interpolated", "missing"]
    entry: CalibrationManifestEntry | None
    reason: str


@dataclass(frozen=True)
class WorkloadKeySchemaContract:
    schema_id: str
    discriminating_features: tuple[str, ...]
    contract_digest: str = field(init=False)

    def __post_init__(self) -> None:
        if not self.schema_id:
            raise ValueError("workload key schema must have an id")
        if not self.discriminating_features:
            raise ValueError("workload key schema must name discriminating features")
        if len(set(self.discriminating_features)) != len(self.discriminating_features):
            raise ValueError("workload key discriminating features must be unique")
        canonical = tuple(sorted(self.discriminating_features))
        object.__setattr__(self, "discriminating_features", canonical)
        object.__setattr__(
            self,
            "contract_digest",
            content_digest(
                {"schema_id": self.schema_id, "discriminating_features": canonical}
            ),
        )


@dataclass(frozen=True)
class WorkloadKeySchemaRegistry:
    """Authoritative schema-id to discriminating-feature binding."""

    registry_id: str
    registry_version: str
    contracts: tuple[WorkloadKeySchemaContract, ...]
    registry_digest: str = field(init=False)

    def __post_init__(self) -> None:
        contracts = tuple(self.contracts)
        object.__setattr__(self, "contracts", contracts)
        if not self.registry_id or not self.registry_version:
            raise ValueError("workload schema registry requires identity and version")
        if not contracts:
            raise ValueError("workload schema registry requires contracts")
        schema_ids = tuple(item.schema_id for item in contracts)
        if len(set(schema_ids)) != len(schema_ids):
            raise ValueError("workload schema registry ids must be unique")
        if any(type(item) is not WorkloadKeySchemaContract for item in contracts):
            raise TypeError("workload schema registry contains an invalid contract")
        object.__setattr__(
            self,
            "registry_digest",
            content_digest(
                {
                    "registry_id": self.registry_id,
                    "registry_version": self.registry_version,
                    "contracts": tuple(
                        (item.schema_id, item.contract_digest)
                        for item in sorted(contracts, key=lambda value: value.schema_id)
                    ),
                }
            ),
        )

    def require(self, schema_id: str) -> WorkloadKeySchemaContract:
        for contract in self.contracts:
            if contract.schema_id == schema_id:
                return contract
        raise KeyError(schema_id)


@dataclass(frozen=True)
class ProjectionAssumption:
    assumption_id: str
    kind: Literal["feature_equal", "actual_equals", "projected_equals"]
    feature: str
    expected: Any = None

    def __post_init__(self) -> None:
        if self.kind not in {"feature_equal", "actual_equals", "projected_equals"}:
            raise ValueError(f"unsupported projection assumption kind: {self.kind!r}")
        if not self.assumption_id or not self.feature:
            raise ValueError("projection assumption requires id and feature")


@dataclass(frozen=True)
class CompatibilityProjectorSpec:
    """Auditable permission to project one workload-key schema to another."""

    projector_id: str
    schema_registry_id: str
    schema_registry_version: str
    schema_registry_digest: str
    source_schema: str
    target_schema: str
    required_features: tuple[str, ...]
    assumptions: tuple[ProjectionAssumption, ...]
    confidence_inputs: tuple[str, ...]
    minimum_confidence: float = 0.8
    deprecated_after: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "required_features", tuple(self.required_features))
        object.__setattr__(self, "assumptions", tuple(self.assumptions))
        object.__setattr__(self, "confidence_inputs", tuple(self.confidence_inputs))
        if not (
            self.schema_registry_id
            and self.schema_registry_version
            and self.schema_registry_digest
        ):
            raise ValueError("projector must bind an authoritative schema registry")
        if not 0.0 <= self.minimum_confidence <= 1.0:
            raise ValueError("projector minimum_confidence must be in [0, 1]")
        if not self.required_features:
            raise ValueError("compatibility projector must name required features")
        if not self.assumptions:
            raise ValueError("compatibility projector must declare assumptions")
        if not self.confidence_inputs:
            raise ValueError("compatibility projector must declare confidence inputs")
        if any(type(item) is not ProjectionAssumption for item in self.assumptions):
            raise TypeError("compatibility projector assumptions must be typed")
        for label, values in (
            ("required feature", self.required_features),
            ("assumption id", tuple(item.assumption_id for item in self.assumptions)),
            ("confidence input", self.confidence_inputs),
        ):
            if len(set(values)) != len(values):
                raise ValueError(f"projector {label}s must be unique")
        if self.deprecated_after is not None:
            date.fromisoformat(self.deprecated_after)


@dataclass(frozen=True)
class CompatibilityProjectionDecision:
    status: Literal["exact_compatible", "capacity_bound", "rejected"]
    reason: str
    projector_id: str
    confidence: float
    validated_assumption_ids: tuple[str, ...] = ()


def _schema_identity(value: str) -> tuple[str, int]:
    text = value.strip()
    if not text:
        raise ValueError("schema version must not be empty")
    match = re.fullmatch(r"(?:(?P<family>.+?)/)?v?(?P<major>\d+)(?:\.\d+)*", text)
    if match is None:
        raise ValueError(f"schema version has no numeric major version: {value!r}")
    return (match.group("family") or "", int(match.group("major")))


def validate_compatibility_projection(
    spec: CompatibilityProjectorSpec,
    *,
    schema_registry: WorkloadKeySchemaRegistry,
    actual_features: Mapping[str, Any],
    projected_features: Mapping[str, Any],
    confidence_evidence: Mapping[str, float],
    as_of: date,
) -> CompatibilityProjectionDecision:
    """Enforce the vNext exact-calibration projection guardrails.

    A low-confidence result is not an exact calibration hit: it explicitly
    falls back to capacity.  Schema/feature/deprecation failures reject the
    projector itself so callers may try another component or report unknown.
    """

    if (
        schema_registry.registry_id != spec.schema_registry_id
        or schema_registry.registry_version != spec.schema_registry_version
        or schema_registry.registry_digest != spec.schema_registry_digest
    ):
        return CompatibilityProjectionDecision(
            "rejected",
            "schema_registry_binding_mismatch",
            spec.projector_id,
            0.0,
        )

    try:
        source_contract = schema_registry.require(spec.source_schema)
        target_contract = schema_registry.require(spec.target_schema)
    except KeyError as error:
        return CompatibilityProjectionDecision(
            "rejected",
            f"unregistered_workload_schema:{error.args[0]}",
            spec.projector_id,
            0.0,
        )

    confidence_values = tuple(
        confidence_evidence.get(item) for item in spec.confidence_inputs
    )
    if any(value is None for value in confidence_values):
        confidence = 0.0
        return CompatibilityProjectionDecision(
            "rejected",
            "confidence_evidence_missing",
            spec.projector_id,
            confidence,
        )
    confidence = min(float(value) for value in confidence_values if value is not None)
    if not 0.0 <= confidence <= 1.0:
        raise ValueError("projection confidence evidence must be in [0, 1]")
    if (
        source_contract.schema_id != spec.source_schema
        or target_contract.schema_id != spec.target_schema
    ):
        return CompatibilityProjectionDecision(
            "rejected",
            "projector_schema_binding_mismatch",
            spec.projector_id,
            confidence,
        )
    source_family, source_major = _schema_identity(spec.source_schema)
    target_family, target_major = _schema_identity(spec.target_schema)
    if source_family != target_family or source_major != target_major:
        return CompatibilityProjectionDecision(
            "rejected",
            "schema_major_version_mismatch",
            spec.projector_id,
            confidence,
        )
    discriminating = set(source_contract.discriminating_features) | set(
        target_contract.discriminating_features
    )
    assumption_kinds: dict[str, dict[str, Any]] = {}
    for assumption in spec.assumptions:
        assumption_kinds.setdefault(assumption.feature, {})[assumption.kind] = (
            assumption.expected
        )
    assumption_covered = {
        feature
        for feature, kinds in assumption_kinds.items()
        if "feature_equal" in kinds
        or (
            "actual_equals" in kinds
            and "projected_equals" in kinds
            and kinds["actual_equals"] == kinds["projected_equals"]
        )
    }
    validated_features = set(spec.required_features) | assumption_covered
    if unvalidated := tuple(sorted(discriminating - validated_features)):
        return CompatibilityProjectionDecision(
            "rejected",
            "unvalidated_discriminating_features:" + ",".join(unvalidated),
            spec.projector_id,
            confidence,
        )
    if spec.deprecated_after is not None and as_of > date.fromisoformat(
        spec.deprecated_after
    ):
        return CompatibilityProjectionDecision(
            "rejected",
            "projector_deprecated",
            spec.projector_id,
            confidence,
        )
    for feature in spec.required_features:
        if feature not in actual_features or feature not in projected_features:
            return CompatibilityProjectionDecision(
                "rejected",
                f"required_feature_missing:{feature}",
                spec.projector_id,
                confidence,
            )
        if actual_features[feature] != projected_features[feature]:
            return CompatibilityProjectionDecision(
                "rejected",
                f"workload_feature_mismatch:{feature}",
                spec.projector_id,
                confidence,
            )
    validated_assumptions: list[str] = []
    for assumption in spec.assumptions:
        if (
            assumption.feature not in actual_features
            or assumption.feature not in projected_features
        ):
            return CompatibilityProjectionDecision(
                "rejected",
                f"assumption_feature_missing:{assumption.assumption_id}",
                spec.projector_id,
                confidence,
            )
        if assumption.kind == "feature_equal":
            valid = (
                actual_features[assumption.feature]
                == projected_features[assumption.feature]
            )
        elif assumption.kind == "actual_equals":
            valid = actual_features[assumption.feature] == assumption.expected
        else:
            valid = projected_features[assumption.feature] == assumption.expected
        if not valid:
            return CompatibilityProjectionDecision(
                "rejected",
                f"projection_assumption_failed:{assumption.assumption_id}",
                spec.projector_id,
                confidence,
            )
        validated_assumptions.append(assumption.assumption_id)
    if confidence < spec.minimum_confidence:
        return CompatibilityProjectionDecision(
            "capacity_bound",
            "projection_confidence_too_low",
            spec.projector_id,
            confidence,
            tuple(validated_assumptions),
        )
    return CompatibilityProjectionDecision(
        "exact_compatible",
        "projection_assumptions_validated",
        spec.projector_id,
        confidence,
        tuple(validated_assumptions),
    )


def _json_pointer(value: Any, pointer: str) -> Any:
    if pointer in ("", "/"):
        return value
    current = value
    for raw in pointer.strip("/").split("/"):
        key = raw.replace("~1", "/").replace("~0", "~")
        current = current[int(key)] if isinstance(current, list) else current[key]
    return current


def _compatibility(value: Mapping[str, Any] | None) -> CompatibilityConstraints:
    from .workload_models.contracts import CompatibilityConstraints

    raw = dict(value or {})
    return CompatibilityConstraints(
        adapter_versions=tuple(raw.get("adapter_versions", ())),
        tilelang_versions=tuple(raw.get("tilelang_versions", ())),
        cuda_versions=tuple(raw.get("cuda_versions", ())),
        component_versions=tuple(raw.get("component_versions", ())),
    )


def _applicability(
    value: Mapping[str, Any] | None,
    *,
    target_arch: str,
) -> CalibrationApplicability | None:
    from .workload_models.contracts import CalibrationApplicability

    if value is None:
        return None
    raw = dict(value)
    return CalibrationApplicability(
        target_kind=str(raw.get("target_kind", "cuda")),
        target_arch=str(raw.get("target_arch", target_arch)),
        sm_clock_mhz=raw.get("sm_clock_mhz"),
        sm_clock_tolerance_mhz=int(raw.get("sm_clock_tolerance_mhz", 0)),
        memory_clock_mhz=raw.get("memory_clock_mhz"),
        clock_lock_state=str(raw.get("clock_lock_state", "unknown")),
        power_limit_w=raw.get("power_limit_w"),
        resident_ctas_per_sm=raw.get("resident_ctas_per_sm"),
        wave_kind=str(raw.get("wave_kind", "any")),
        active_ctas=raw.get("active_ctas"),
        compatibility=_compatibility(raw.get("compatibility")),
        extensions=raw.get("extensions", {}),
    )


def _key_mapping(value: WorkloadExecutionKey | Mapping[str, Any]) -> Mapping[str, Any]:
    from .workload_models.contracts import FrozenJsonMap, WorkloadExecutionKey

    if type(value) is WorkloadExecutionKey:
        return {
            "schema_version": value.schema_version,
            "subject_kind": value.subject_kind,
            "workload": dict(value.workload),
            "implementation": dict(value.implementation),
        }
    return FrozenJsonMap(value)


def _compatibility_matches(
    expected: CompatibilityConstraints,
    actual: CompatibilityConstraints,
) -> bool:
    for name in (
        "adapter_versions",
        "tilelang_versions",
        "cuda_versions",
        "component_versions",
    ):
        allowed = set(getattr(expected, name))
        observed = set(getattr(actual, name))
        if allowed and not (allowed & observed):
            return False
    return True


def _applicability_matches(
    expected: CalibrationApplicability,
    actual: CalibrationApplicability,
) -> tuple[bool, str]:
    if (
        expected.target_kind != actual.target_kind
        or expected.target_arch != actual.target_arch
    ):
        return False, "target kind/architecture differs"
    if expected.sm_clock_mhz is not None:
        if actual.sm_clock_mhz is None:
            return False, "SM clock is required but unknown"
        tolerance = expected.sm_clock_tolerance_mhz
        if abs(expected.sm_clock_mhz - actual.sm_clock_mhz) > tolerance:
            return False, "SM clock is outside the calibrated tolerance"
    if (
        expected.memory_clock_mhz is not None
        and expected.memory_clock_mhz != actual.memory_clock_mhz
    ):
        return False, "memory clock differs"
    if (
        expected.clock_lock_state != "unknown"
        and expected.clock_lock_state != actual.clock_lock_state
    ):
        return False, "clock lock state differs"
    if (
        expected.power_limit_w is not None
        and expected.power_limit_w != actual.power_limit_w
    ):
        return False, "power limit differs"
    if (
        expected.resident_ctas_per_sm is not None
        and expected.resident_ctas_per_sm != actual.resident_ctas_per_sm
    ):
        return False, "resident CTAs per SM differs"
    if expected.wave_kind != "any" and expected.wave_kind != actual.wave_kind:
        return False, "wave kind differs"
    if expected.active_ctas is not None and expected.active_ctas != actual.active_ctas:
        return False, "active CTA count differs"
    if not _compatibility_matches(expected.compatibility, actual.compatibility):
        return False, "software/component compatibility differs"
    return True, "applicability matched"


def load_calibration_manifest(path: str | Path) -> CalibrationManifest:
    manifest_path = Path(path).expanduser().resolve()
    raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    entries: list[CalibrationManifestEntry] = []
    for spec in raw["entries"]:
        payload_path = (manifest_path.parent / spec["source"]).resolve()
        payload_document = json.loads(payload_path.read_text(encoding="utf-8"))
        payload = _json_pointer(payload_document, spec.get("json_pointer", ""))
        actual_digest = content_digest(payload)
        if actual_digest != spec["payload_digest"]:
            raise ValueError(
                f"calibration payload digest mismatch for {spec['entry_id']}: "
                f"expected {spec['payload_digest']}, got {actual_digest}"
            )
        key = spec.get("workload_key", payload.get("key"))
        if not isinstance(key, dict):
            raise TypeError(f"calibration entry {spec['entry_id']} has no mapping key")
        entries.append(
            CalibrationManifestEntry(
                entry_id=spec["entry_id"],
                primitive=spec["primitive"],
                key=key,
                payload=payload,
                payload_digest=actual_digest,
                validity=dict(spec.get("validity", {})),
                interpolation=spec.get("interpolation"),
                component_schema=spec.get("component_schema"),
                calibration_schema=spec.get("calibration_schema"),
                applicability=_applicability(
                    spec.get("applicability"),
                    target_arch=raw["target_arch"],
                ),
                projection=(
                    None if spec.get("projection") is None else dict(spec["projection"])
                ),
            )
        )
    digest_payload = {
        key: value for key, value in raw.items() if key != "manifest_digest"
    }
    manifest_digest = content_digest(digest_payload)
    declared = raw.get("manifest_digest")
    if declared is not None and declared != manifest_digest:
        raise ValueError(
            f"manifest digest mismatch: expected {declared}, got {manifest_digest}"
        )
    return CalibrationManifest(
        schema_version=raw["schema_version"],
        pack_id=raw["pack_id"],
        gpu_profile=raw["gpu_profile"],
        target_arch=raw["target_arch"],
        manifest_digest=manifest_digest,
        entries=tuple(entries),
        source_path=str(manifest_path),
        replaces=tuple(raw.get("replaces", ())),
        compatibility=(
            None if raw.get("compatibility") is None else dict(raw["compatibility"])
        ),
    )


class CalibrationRegistry:
    def __init__(self) -> None:
        self._packs: dict[str, CalibrationManifest] = {}

    def register(self, manifest: CalibrationManifest) -> None:
        if type(manifest) is not CalibrationManifest:
            raise TypeError("calibration registration requires exact CalibrationManifest")
        source_path = Path(manifest.source_path)
        if not source_path.is_file():
            raise ValueError("calibration registration requires a manifest source file")
        authoritative = load_calibration_manifest(source_path)
        if (
            manifest.pack_id != authoritative.pack_id
            or manifest.manifest_digest != authoritative.manifest_digest
        ):
            raise ValueError("calibration manifest changed before registration")
        if authoritative.pack_id in self._packs:
            raise ValueError(
                f"calibration pack already registered: {authoritative.pack_id}"
            )
        entries = tuple(
            CalibrationManifestEntry(
                entry_id=item.entry_id,
                primitive=item.primitive,
                key=dict(item.key),
                payload=dict(item.payload),
                payload_digest=item.payload_digest,
                validity=dict(item.validity),
                interpolation=(
                    None if item.interpolation is None else dict(item.interpolation)
                ),
                component_schema=item.component_schema,
                calibration_schema=item.calibration_schema,
                applicability=item.applicability,
                projection=None if item.projection is None else dict(item.projection),
            )
            for item in authoritative.entries
        )
        snapshot = CalibrationManifest(
            schema_version=authoritative.schema_version,
            pack_id=authoritative.pack_id,
            gpu_profile=authoritative.gpu_profile,
            target_arch=authoritative.target_arch,
            manifest_digest=authoritative.manifest_digest,
            entries=entries,
            source_path=authoritative.source_path,
            replaces=tuple(authoritative.replaces),
            compatibility=(
                None
                if authoritative.compatibility is None
                else dict(authoritative.compatibility)
            ),
        )
        self._packs[snapshot.pack_id] = snapshot

    def load(self, path: str | Path) -> CalibrationManifest:
        manifest = load_calibration_manifest(path)
        self.register(manifest)
        return manifest

    def resolve(self, value: str | Path) -> CalibrationManifest:
        text = str(value)
        if text in self._packs:
            return self._packs[text]
        path = Path(value)
        if path.exists():
            return self.load(path)
        raise KeyError(
            f"unknown calibration pack {text!r}; available: {sorted(self._packs)}"
        )

    def match(
        self, pack: CalibrationManifest, primitive: str, key: Mapping[str, Any]
    ) -> CalibrationMatch:
        if type(pack) is not CalibrationManifest:
            return CalibrationMatch(
                "missing", None, "calibration pack has an unsupported runtime type"
            )
        registered = self._packs.get(pack.pack_id)
        if registered is None:
            return CalibrationMatch(
                "missing", None, "calibration pack is not registered"
            )
        from .workload_models.contracts import FrozenJsonMap

        canonical_key = content_digest(FrozenJsonMap(key))
        candidates = [
            entry
            for entry in registered.entries
            if entry.primitive == primitive
            and content_digest(entry.key) == canonical_key
        ]
        if len(candidates) == 1:
            return CalibrationMatch(
                "exact", candidates[0], "full primitive execution key matched"
            )
        if len(candidates) > 1:
            raise ValueError(
                f"ambiguous exact calibration key for primitive {primitive!r}"
            )
        return CalibrationMatch(
            "missing", None, "no exact primitive execution key matched"
        )

    def match_workload(
        self,
        pack: CalibrationManifest,
        component_schema: str,
        key: WorkloadExecutionKey | Mapping[str, Any],
        applicability: CalibrationApplicability,
    ) -> CalibrationMatch:
        if type(pack) is not CalibrationManifest:
            return CalibrationMatch(
                "missing", None, "calibration pack has an unsupported runtime type"
            )
        registered = self._packs.get(pack.pack_id)
        if registered is None:
            return CalibrationMatch(
                "missing", None, "calibration pack is not registered"
            )
        from .workload_models.contracts import FrozenJsonMap

        canonical_key = content_digest(FrozenJsonMap(_key_mapping(key)))
        keyed = [
            entry
            for entry in registered.entries
            if entry.component_schema == component_schema
            and content_digest(entry.key) == canonical_key
        ]
        applicable: list[CalibrationManifestEntry] = []
        rejected: list[str] = []
        for entry in keyed:
            if entry.applicability is None:
                rejected.append(f"{entry.entry_id}: no structured applicability")
                continue
            matched, reason = _applicability_matches(entry.applicability, applicability)
            if matched:
                applicable.append(entry)
            else:
                rejected.append(f"{entry.entry_id}: {reason}")
        if len(applicable) == 1:
            return CalibrationMatch(
                "exact", applicable[0], "workload key and applicability matched"
            )
        if len(applicable) > 1:
            raise ValueError(
                f"ambiguous exact calibration for component {component_schema!r}"
            )
        if keyed:
            return CalibrationMatch("missing", None, "; ".join(rejected))
        return CalibrationMatch(
            "missing", None, "no exact component workload key matched"
        )

    def pack_ids(self) -> tuple[str, ...]:
        return tuple(sorted(self._packs))


def default_calibration_registry() -> CalibrationRegistry:
    registry = CalibrationRegistry()
    roots = []
    configured = os.environ.get("TILESIGHT_TILELANG_CALIBRATION_ROOT")
    if configured:
        roots.append(Path(configured).expanduser())
    roots.extend(
        (
            Path(__file__).resolve().parents[2] / "calibration_packs",
            Path(sys.prefix) / "share" / "tilesight-for-tilelang" / "calibration_packs",
        )
    )
    for root in roots:
        manifests = sorted(root.glob("*/manifest.json")) if root.is_dir() else []
        supported = []
        for manifest in manifests:
            header = json.loads(manifest.read_text(encoding="utf-8"))
            if header.get("schema_version") == "0.3":
                supported.append(manifest)
        if supported:
            for manifest in supported:
                registry.load(manifest)
            break
    return registry
