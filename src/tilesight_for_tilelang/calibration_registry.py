"""Manifest-backed primitive calibration packs with exact matching."""

from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
import sys
from typing import TYPE_CHECKING, Any, Literal, Mapping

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
    key: dict[str, Any]
    payload: dict[str, Any]
    payload_digest: str
    validity: dict[str, Any]
    interpolation: dict[str, Any] | None = None
    component_schema: str | None = None
    calibration_schema: str | None = None
    applicability: CalibrationApplicability | None = None
    projection: dict[str, Any] | None = None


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
    compatibility: dict[str, Any] | None = None


@dataclass(frozen=True)
class CalibrationMatch:
    status: Literal["exact", "interpolated", "missing"]
    entry: CalibrationManifestEntry | None
    reason: str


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


def _key_mapping(value: WorkloadExecutionKey | Mapping[str, Any]) -> dict[str, Any]:
    from .workload_models.contracts import WorkloadExecutionKey

    if isinstance(value, WorkloadExecutionKey):
        return {
            "schema_version": value.schema_version,
            "subject_kind": value.subject_kind,
            "workload": dict(value.workload),
            "implementation": dict(value.implementation),
        }
    return dict(value)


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
    if expected.target_kind != actual.target_kind or expected.target_arch != actual.target_arch:
        return False, "target kind/architecture differs"
    if expected.sm_clock_mhz is not None:
        if actual.sm_clock_mhz is None:
            return False, "SM clock is required but unknown"
        tolerance = expected.sm_clock_tolerance_mhz
        if abs(expected.sm_clock_mhz - actual.sm_clock_mhz) > tolerance:
            return False, "SM clock is outside the calibrated tolerance"
    if expected.memory_clock_mhz is not None and expected.memory_clock_mhz != actual.memory_clock_mhz:
        return False, "memory clock differs"
    if expected.clock_lock_state != "unknown" and expected.clock_lock_state != actual.clock_lock_state:
        return False, "clock lock state differs"
    if expected.power_limit_w is not None and expected.power_limit_w != actual.power_limit_w:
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
            raise ValueError(f"calibration entry {spec['entry_id']} has no mapping key")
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
    digest_payload = {key: value for key, value in raw.items() if key != "manifest_digest"}
    manifest_digest = content_digest(digest_payload)
    declared = raw.get("manifest_digest")
    if declared is not None and declared != manifest_digest:
        raise ValueError(f"manifest digest mismatch: expected {declared}, got {manifest_digest}")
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
        if manifest.pack_id in self._packs:
            raise ValueError(f"calibration pack already registered: {manifest.pack_id}")
        self._packs[manifest.pack_id] = manifest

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
        raise KeyError(f"unknown calibration pack {text!r}; available: {sorted(self._packs)}")

    def match(self, pack: CalibrationManifest, primitive: str, key: Mapping[str, Any]) -> CalibrationMatch:
        canonical_key = content_digest(dict(key))
        candidates = [
            entry
            for entry in pack.entries
            if entry.primitive == primitive and content_digest(entry.key) == canonical_key
        ]
        if len(candidates) == 1:
            return CalibrationMatch("exact", candidates[0], "full primitive execution key matched")
        if len(candidates) > 1:
            raise ValueError(f"ambiguous exact calibration key for primitive {primitive!r}")
        return CalibrationMatch("missing", None, "no exact primitive execution key matched")

    def match_workload(
        self,
        pack: CalibrationManifest,
        component_schema: str,
        key: WorkloadExecutionKey | Mapping[str, Any],
        applicability: CalibrationApplicability,
    ) -> CalibrationMatch:
        canonical_key = content_digest(_key_mapping(key))
        keyed = [
            entry
            for entry in pack.entries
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
            return CalibrationMatch("exact", applicable[0], "workload key and applicability matched")
        if len(applicable) > 1:
            raise ValueError(
                f"ambiguous exact calibration for component {component_schema!r}"
            )
        if keyed:
            return CalibrationMatch("missing", None, "; ".join(rejected))
        return CalibrationMatch("missing", None, "no exact component workload key matched")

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
        if manifests:
            for manifest in manifests:
                registry.load(manifest)
            break
    return registry
