"""Deterministic, snapshot-based workload component registration."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from importlib import metadata
from typing import Any

from ..contracts import content_digest
from ..serialization import to_jsonable
from .contracts import TargetCapabilities, WorkloadModelComponent


ENTRY_POINT_GROUP = "tilesight_for_tilelang.workload_models"


class ComponentRegistryError(RuntimeError):
    pass


class ComponentNotFoundError(ComponentRegistryError):
    pass


class AmbiguousComponentError(ComponentRegistryError):
    pass


@dataclass(frozen=True)
class ComponentRegistration:
    schema_id: str
    implementation_id: str
    factory: Callable[[], WorkloadModelComponent] = field(compare=False, repr=False)
    supported_fact_schemas: tuple[str, ...] = ()
    target_kinds: tuple[str, ...] = ()
    target_arches: tuple[str, ...] = ()
    calibration_schemas: tuple[str, ...] = ()
    model_evidence_schema: str = "cost-evidence/v1"
    distribution: str = "local"
    distribution_version: str = "0"
    priority: int = 0

    def __post_init__(self) -> None:
        if not self.schema_id or not self.implementation_id:
            raise ValueError("component schema_id and implementation_id are required")
        if not callable(self.factory):
            raise TypeError("component factory must be callable")
        for field_name in (
            "supported_fact_schemas",
            "target_kinds",
            "target_arches",
            "calibration_schemas",
        ):
            values = getattr(self, field_name)
            if len(values) != len(set(values)):
                raise ValueError(f"{field_name} cannot contain duplicates")

    def metadata(self) -> dict[str, Any]:
        return {
            "schema_id": self.schema_id,
            "implementation_id": self.implementation_id,
            "supported_fact_schemas": self.supported_fact_schemas,
            "target_kinds": self.target_kinds,
            "target_arches": self.target_arches,
            "calibration_schemas": self.calibration_schemas,
            "model_evidence_schema": self.model_evidence_schema,
            "distribution": self.distribution,
            "distribution_version": self.distribution_version,
            "priority": self.priority,
        }


def _entry_point_name(schema_id: str) -> str:
    return schema_id.replace("/", "__")


def _distribution_identity(entry_point: Any) -> tuple[str, str]:
    distribution = getattr(entry_point, "dist", None)
    if distribution is None:
        return "unknown", "unknown"
    name = getattr(distribution, "name", None)
    version = getattr(distribution, "version", None)
    if name is None:
        metadata_value = getattr(distribution, "metadata", {})
        name = metadata_value.get("Name", "unknown")
    return str(name), str(version or "unknown")


class WorkloadModelCatalog:
    """Mutable construction object; never used directly during analysis."""

    def __init__(self) -> None:
        self._registrations: dict[tuple[str, str], ComponentRegistration] = {}
        self._entry_points: list[Any] = []

    def register(self, registration: ComponentRegistration) -> None:
        identity = (registration.schema_id, registration.implementation_id)
        if identity in self._registrations:
            raise ValueError(f"component registration already exists: {identity!r}")
        self._registrations[identity] = registration

    def index_entry_points(self, entry_points: Iterable[Any] | None = None) -> None:
        if entry_points is None:
            discovered = metadata.entry_points()
            entry_points = (
                discovered.select(group=ENTRY_POINT_GROUP)
                if hasattr(discovered, "select")
                else discovered.get(ENTRY_POINT_GROUP, ())
            )
        known = {
            (item.name, item.value, *_distribution_identity(item))
            for item in self._entry_points
        }
        for item in entry_points:
            identity = (item.name, item.value, *_distribution_identity(item))
            if identity not in known:
                self._entry_points.append(item)
                known.add(identity)

    def freeze(self, target: TargetCapabilities) -> "WorkloadModelRegistry":
        return WorkloadModelRegistry(
            target=target,
            registrations=tuple(
                sorted(
                    self._registrations.values(),
                    key=lambda item: (item.schema_id, item.implementation_id),
                )
            ),
            indexed_entry_points=tuple(
                sorted(
                    self._entry_points,
                    key=lambda item: (
                        item.name,
                        item.value,
                        *_distribution_identity(item),
                    ),
                )
            ),
        )


class WorkloadModelRegistry:
    """Immutable registration snapshot with lazy factory/entry-point loading."""

    def __init__(
        self,
        *,
        target: TargetCapabilities,
        registrations: tuple[ComponentRegistration, ...],
        indexed_entry_points: tuple[Any, ...] = (),
    ) -> None:
        self.target = target
        self._registrations = list(registrations)
        self._indexed_entry_points = indexed_entry_points
        self._loaded_entry_point_schemas: set[str] = set()
        self._instances: dict[tuple[str, str], WorkloadModelComponent] = {}
        self.snapshot_digest = content_digest(
            to_jsonable({
                "target": target,
                "registrations": tuple(item.metadata() for item in registrations),
                "entry_points": tuple(
                    {
                        "name": item.name,
                        "value": item.value,
                        "distribution": _distribution_identity(item)[0],
                        "distribution_version": _distribution_identity(item)[1],
                    }
                    for item in indexed_entry_points
                ),
            })
        )

    def registrations(self) -> tuple[ComponentRegistration, ...]:
        return tuple(
            sorted(
                self._registrations,
                key=lambda item: (item.schema_id, item.implementation_id),
            )
        )

    @staticmethod
    def _registration_values(value: Any) -> tuple[ComponentRegistration, ...]:
        if isinstance(value, ComponentRegistration):
            return (value,)
        if callable(value):
            return WorkloadModelRegistry._registration_values(value())
        if isinstance(value, Iterable) and not isinstance(value, (str, bytes)):
            result = tuple(value)
            if all(isinstance(item, ComponentRegistration) for item in result):
                return result
        raise TypeError(
            "workload-model entry point must provide ComponentRegistration "
            "or an iterable/factory of registrations"
        )

    def _load_entry_points(self, schema_id: str) -> None:
        if schema_id in self._loaded_entry_point_schemas:
            return
        self._loaded_entry_point_schemas.add(schema_id)
        expected_name = _entry_point_name(schema_id)
        existing = {
            (item.schema_id, item.implementation_id) for item in self._registrations
        }
        for entry_point in self._indexed_entry_points:
            if entry_point.name != expected_name:
                continue
            for registration in self._registration_values(entry_point.load()):
                if registration.schema_id != schema_id:
                    raise ComponentRegistryError(
                        f"entry point {entry_point.name!r} produced schema "
                        f"{registration.schema_id!r}, expected {schema_id!r}"
                    )
                identity = (registration.schema_id, registration.implementation_id)
                if identity in existing:
                    raise ComponentRegistryError(
                        f"entry point produced duplicate component registration {identity!r}"
                    )
                self._registrations.append(registration)
                existing.add(identity)

    @staticmethod
    def _supports(values: tuple[str, ...], requested: str | None) -> bool:
        return requested is None or not values or requested in values

    def _compatible(
        self,
        registration: ComponentRegistration,
        calibration_schema: str | None,
    ) -> bool:
        return all(
            (
                self._supports(registration.target_kinds, self.target.target_kind),
                self._supports(registration.target_arches, self.target.target_arch),
                self._supports(
                    registration.supported_fact_schemas, self.target.fact_schema
                ),
                self._supports(registration.calibration_schemas, calibration_schema),
            )
        )

    def _specificity(
        self,
        registration: ComponentRegistration,
        calibration_schema: str | None,
    ) -> tuple[int, int, int]:
        dimensions = (
            registration.target_kinds,
            registration.target_arches,
            registration.supported_fact_schemas,
            registration.calibration_schemas if calibration_schema is not None else (),
        )
        constrained = tuple(values for values in dimensions if values)
        return (
            len(constrained),
            -sum(len(values) for values in constrained),
            registration.priority,
        )

    def resolve_registration(
        self,
        schema_id: str,
        *,
        calibration_schema: str | None = None,
        implementation_id: str | None = None,
    ) -> ComponentRegistration:
        self._load_entry_points(schema_id)
        candidates = tuple(
            item
            for item in self._registrations
            if item.schema_id == schema_id
            and (implementation_id is None or item.implementation_id == implementation_id)
            and self._compatible(item, calibration_schema)
        )
        if not candidates:
            suffix = (
                f" implementation {implementation_id!r}" if implementation_id is not None else ""
            )
            raise ComponentNotFoundError(
                f"no compatible component for schema {schema_id!r}{suffix}"
            )
        if implementation_id is not None:
            if len(candidates) != 1:
                raise AmbiguousComponentError(
                    f"explicit component identity is not unique: {implementation_id!r}"
                )
            return candidates[0]

        scored = tuple(
            (self._specificity(item, calibration_schema), item) for item in candidates
        )
        best_score = max(score for score, _item in scored)
        best = tuple(item for score, item in scored if score == best_score)
        if len(best) != 1:
            raise AmbiguousComponentError(
                f"ambiguous component schema {schema_id!r}: "
                f"{sorted(item.implementation_id for item in best)}"
            )
        return best[0]

    def resolve(
        self,
        schema_id: str,
        *,
        calibration_schema: str | None = None,
        implementation_id: str | None = None,
    ) -> WorkloadModelComponent:
        registration = self.resolve_registration(
            schema_id,
            calibration_schema=calibration_schema,
            implementation_id=implementation_id,
        )
        identity = (registration.schema_id, registration.implementation_id)
        component = self._instances.get(identity)
        if component is None:
            component = registration.factory()
            if not isinstance(component, WorkloadModelComponent):
                raise TypeError(
                    f"factory for {identity!r} did not return WorkloadModelComponent"
                )
            if component.component_id != registration.schema_id:
                raise ValueError(
                    f"component ID {component.component_id!r} does not match registration "
                    f"schema {registration.schema_id!r}"
                )
            self._instances[identity] = component
        return component


__all__ = [
    "AmbiguousComponentError",
    "ComponentNotFoundError",
    "ComponentRegistration",
    "ComponentRegistryError",
    "ENTRY_POINT_GROUP",
    "WorkloadModelCatalog",
    "WorkloadModelRegistry",
]
