"""Cost-free Work component selection for the new lowering path."""

from __future__ import annotations

from dataclasses import dataclass

from ..models import Diagnostic
from .contracts import CostBindingDescriptor, LogicalWorkSpec


@dataclass(frozen=True)
class WorkComponentDescriptor:
    component_id: str
    accepted_work_schema: str
    accepted_kind: str
    required_attrs: tuple[str, ...]
    accepted_attrs: tuple[str, ...]
    logical_resources: tuple[str, ...]
    calibration_key_attrs: tuple[str, ...]
    context_fields: tuple[str, ...]

    def __post_init__(self) -> None:
        for label, value in (
            ("component_id", self.component_id),
            ("accepted_work_schema", self.accepted_work_schema),
            ("accepted_kind", self.accepted_kind),
        ):
            if type(value) is not str or not value:
                raise ValueError(f"{label} must be a non-empty string")
        for label, values in (
            ("required_attrs", self.required_attrs),
            ("accepted_attrs", self.accepted_attrs),
            ("logical_resources", self.logical_resources),
            ("calibration_key_attrs", self.calibration_key_attrs),
            ("context_fields", self.context_fields),
        ):
            if len(values) != len(set(values)):
                raise ValueError(f"{label} cannot contain duplicates")
        if not self.logical_resources:
            raise ValueError("a Work component must declare logical resources")
        if not set(self.required_attrs).issubset(self.accepted_attrs):
            raise ValueError("required_attrs must be included in accepted_attrs")
        if not set(self.calibration_key_attrs).issubset(self.accepted_attrs):
            raise ValueError("calibration_key_attrs must be included in accepted_attrs")
        if self.accepted_kind not in {
            "transfer",
            "contraction",
            "pointwise",
            "reduction",
        }:
            raise ValueError(f"unknown accepted Work kind: {self.accepted_kind!r}")

    def accepts(self, work: LogicalWorkSpec) -> bool:
        attrs = {key for key, _value in work.attrs}
        return (
            work.schema_version == self.accepted_work_schema
            and work.kind == self.accepted_kind
            and set(self.required_attrs).issubset(attrs)
            and attrs.issubset(self.accepted_attrs)
        )

    def bind(self, *, phase_id: str, work: LogicalWorkSpec) -> CostBindingDescriptor:
        attrs = dict(work.attrs)
        missing = set(self.calibration_key_attrs) - set(attrs)
        if missing:
            raise ValueError(
                f"component {self.component_id} lacks calibration attrs {sorted(missing)}"
            )
        return CostBindingDescriptor(
            phase_id=phase_id,
            component_id=self.component_id,
            accepted_work_schema=self.accepted_work_schema,
            logical_resources=self.logical_resources,
            calibration_key_fields=tuple(
                (name, attrs[name]) for name in self.calibration_key_attrs
            ),
            context_fields=self.context_fields,
        )


@dataclass(frozen=True)
class ComponentSelection:
    binding: CostBindingDescriptor | None
    status: str
    diagnostics: tuple[Diagnostic, ...]

    def __post_init__(self) -> None:
        if self.status not in {"complete", "partial", "unsupported", "failed"}:
            raise ValueError(f"unknown component selection status: {self.status!r}")
        if (self.binding is not None) != (self.status == "complete"):
            raise ValueError("only a complete component selection may carry a binding")
        if (self.status == "complete") == bool(self.diagnostics):
            raise ValueError("component selection diagnostics disagree with status")


class WorkComponentRegistry:
    """Versioned registry whose selection depends only on Work kind/attrs."""

    def __init__(self) -> None:
        self._descriptors: dict[str, WorkComponentDescriptor] = {}

    def register(self, descriptor: WorkComponentDescriptor) -> None:
        if descriptor.component_id in self._descriptors:
            raise ValueError(f"duplicate Work component: {descriptor.component_id}")
        self._descriptors[descriptor.component_id] = descriptor

    def descriptors(self) -> tuple[WorkComponentDescriptor, ...]:
        return tuple(self._descriptors[key] for key in sorted(self._descriptors))

    def select(self, *, phase_id: str, work: LogicalWorkSpec) -> ComponentSelection:
        candidates = tuple(item for item in self.descriptors() if item.accepts(work))
        if len(candidates) == 1:
            try:
                return ComponentSelection(
                    candidates[0].bind(phase_id=phase_id, work=work), "complete", ()
                )
            except ValueError as error:
                return ComponentSelection(
                    None,
                    "partial",
                    (_diagnostic("DAG_COMPONENT_KEY_INCOMPLETE", str(error)),),
                )
        if not candidates:
            return ComponentSelection(
                None,
                "unsupported",
                (
                    _diagnostic(
                        "DAG_COMPONENT_UNREGISTERED",
                        f"no component accepts {work.schema_version}/{work.kind}",
                    ),
                ),
            )
        return ComponentSelection(
            None,
            "failed",
            (
                _diagnostic(
                    "DAG_COMPONENT_AMBIGUOUS",
                    f"multiple components accept the Work: "
                    f"{[item.component_id for item in candidates]}",
                ),
            ),
        )


def _diagnostic(code: str, message: str) -> Diagnostic:
    return Diagnostic(
        code=code,
        severity="error",
        message=message,
        category="internal" if code.endswith("AMBIGUOUS") else "unsupported",
        stage="work_component_select",
        boundary="adapter.lowering.component_select",
    )


__all__ = [
    "ComponentSelection",
    "WorkComponentDescriptor",
    "WorkComponentRegistry",
]
