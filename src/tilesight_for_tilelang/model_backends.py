"""Model-solver backend registration independent of workload recognition."""

from __future__ import annotations

from dataclasses import dataclass, field
from importlib import metadata
from typing import Any, Callable, Protocol, runtime_checkable

from .contracts import content_digest


MODEL_BACKEND_ENTRY_POINT_GROUP = "tilesight_for_tilelang.model_backends"


@runtime_checkable
class ModelBackend(Protocol):
    backend_id: str
    graph_schemas: tuple[str, ...]
    timing_schemas: tuple[str, ...]

    def evaluate(self, bundle: Any, **options: Any) -> tuple[Any, Any]: ...


@dataclass(frozen=True)
class ModelBackendRegistration:
    backend_id: str
    implementation_id: str
    factory: Callable[[], ModelBackend] = field(compare=False, repr=False)
    priority: int = 0


class ModelBackendRegistry:
    def __init__(
        self,
        registrations: tuple[ModelBackendRegistration, ...],
        *,
        entry_points: tuple[Any, ...] = (),
    ) -> None:
        identities = tuple((item.backend_id, item.implementation_id) for item in registrations)
        if len(identities) != len(set(identities)):
            raise ValueError("model backend registration identities must be unique")
        self._registrations = registrations
        self._entry_points = entry_points
        self._instances: dict[tuple[str, str], ModelBackend] = {}
        self.snapshot_digest = content_digest(
            {
                "registrations": tuple(
                    {
                        "backend_id": item.backend_id,
                        "implementation_id": item.implementation_id,
                        "priority": item.priority,
                    }
                    for item in registrations
                ),
                "entry_points": tuple(
                    {"name": item.name, "value": item.value} for item in entry_points
                ),
            }
        )

    def _candidates(self, backend_id: str) -> tuple[ModelBackendRegistration, ...]:
        registrations = list(
            item for item in self._registrations if item.backend_id == backend_id
        )
        for entry_point in self._entry_points:
            if entry_point.name != backend_id:
                continue
            value = entry_point.load()
            value = value() if callable(value) and not isinstance(value, ModelBackendRegistration) else value
            values = (value,) if isinstance(value, ModelBackendRegistration) else tuple(value)
            registrations.extend(values)
        return tuple(registrations)

    def resolve(
        self,
        backend_id: str,
        *,
        implementation_id: str | None = None,
    ) -> ModelBackend:
        candidates = tuple(
            item
            for item in self._candidates(backend_id)
            if implementation_id is None or item.implementation_id == implementation_id
        )
        if not candidates:
            raise KeyError(f"no model backend registered for {backend_id!r}")
        if implementation_id is None:
            priority = max(item.priority for item in candidates)
            candidates = tuple(item for item in candidates if item.priority == priority)
        if len(candidates) != 1:
            raise ValueError(
                f"ambiguous model backend {backend_id!r}: "
                f"{sorted(item.implementation_id for item in candidates)}"
            )
        registration = candidates[0]
        identity = (registration.backend_id, registration.implementation_id)
        if identity not in self._instances:
            backend = registration.factory()
            if not isinstance(backend, ModelBackend):
                raise TypeError(f"model backend factory {identity!r} returned an invalid object")
            self._instances[identity] = backend
        return self._instances[identity]


class TileSightModelBackend:
    backend_id = "tilesight"
    graph_schemas = ("analysis-plan-bundle/0.3",)
    timing_schemas = ("phase-cost/v1",)

    def evaluate(self, bundle: Any, **options: Any) -> tuple[Any, Any]:
        from .outcome import _profile_analysis_bundle_tilesight

        return _profile_analysis_bundle_tilesight(bundle, **options)


def default_model_backend_registry() -> ModelBackendRegistry:
    discovered = metadata.entry_points()
    entry_points = tuple(
        discovered.select(group=MODEL_BACKEND_ENTRY_POINT_GROUP)
        if hasattr(discovered, "select")
        else discovered.get(MODEL_BACKEND_ENTRY_POINT_GROUP, ())
    )
    return ModelBackendRegistry(
        (
            ModelBackendRegistration(
                "tilesight",
                "builtin.tilesight_new_api/v1",
                TileSightModelBackend,
            ),
        ),
        entry_points=entry_points,
    )


__all__ = [
    "MODEL_BACKEND_ENTRY_POINT_GROUP",
    "ModelBackend",
    "ModelBackendRegistration",
    "ModelBackendRegistry",
    "TileSightModelBackend",
    "default_model_backend_registry",
]
