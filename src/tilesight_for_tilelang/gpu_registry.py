"""Stable GPU names separated from calibration-pack selection."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

from .models import DeviceInfo, Diagnostic
from .physical_extractor import PhysicalArchLimits


@dataclass(frozen=True)
class GPUProfile:
    name: str
    aliases: tuple[str, ...]
    compile_target: str
    tilesight_arch_name: str
    physical_limits: PhysicalArchLimits
    compute_capability: tuple[int, int]
    device_name_tokens: tuple[str, ...]
    default_calibration_pack: str | None = None
    model_sm_clock_mhz: int | None = None
    model_clock_lock_state: Literal["locked", "unlocked", "unknown"] = "unknown"

    def make_tilesight_arch(self, calibration: str = "microbench") -> Any:
        from .architecture import make_tilesight_arch

        return make_tilesight_arch(self.tilesight_arch_name, calibration)


class GPURegistry:
    def __init__(self) -> None:
        self._profiles: dict[str, GPUProfile] = {}
        self._aliases: dict[str, str] = {}

    @staticmethod
    def _normalize(name: str) -> str:
        return name.strip().lower().replace("-", "_").replace(" ", "_")

    def register(self, profile: GPUProfile) -> None:
        canonical = self._normalize(profile.name)
        names = (profile.name, *profile.aliases)
        normalized = tuple(self._normalize(name) for name in names)
        collisions = [name for name in normalized if name in self._aliases]
        if canonical in self._profiles or collisions:
            raise ValueError(f"GPU profile name/alias already registered: {collisions or [canonical]}")
        self._profiles[canonical] = profile
        for name in normalized:
            self._aliases[name] = canonical

    def resolve(self, name: str) -> GPUProfile:
        normalized = self._normalize(name)
        canonical = self._aliases.get(normalized)
        if canonical is None:
            raise KeyError(f"unknown GPU profile {name!r}; available: {sorted(self._profiles)}")
        return self._profiles[canonical]

    def names(self) -> tuple[str, ...]:
        return tuple(sorted(self._profiles))

    def validate_device(self, profile: GPUProfile, device: DeviceInfo) -> tuple[Diagnostic, ...]:
        diagnostics: list[Diagnostic] = []
        if device.compute_capability != profile.compute_capability:
            diagnostics.append(
                Diagnostic(
                    "DEVICE_COMPUTE_CAPABILITY_MISMATCH",
                    "error",
                    f"device capability {device.compute_capability} does not match "
                    f"GPU profile {profile.name} capability {profile.compute_capability}",
                    category="user",
                    stage="physical",
                )
            )
        lowered_name = device.name.lower()
        if profile.device_name_tokens and not any(token.lower() in lowered_name for token in profile.device_name_tokens):
            diagnostics.append(
                Diagnostic(
                    "DEVICE_NAME_PROFILE_MISMATCH",
                    "warning",
                    f"device name {device.name!r} does not match GPU profile {profile.name!r}",
                    category="user",
                    stage="physical",
                )
            )
        return tuple(diagnostics)


def _builtins() -> GPURegistry:
    registry = GPURegistry()
    registry.register(
        GPUProfile(
            "h200",
            ("h200_sxm", "h200_nvl"),
            "sm_90a",
            "h200",
            PhysicalArchLimits(2048, 32, 65536, 227328),
            (9, 0),
            ("h200",),
            "h200-sm90a-1500mhz-v3",
            1500,
            "locked",
        )
    )
    registry.register(
        GPUProfile(
            "h100_sxm",
            ("h100-sxm",),
            "sm_90a",
            "h100_sxm",
            PhysicalArchLimits(2048, 32, 65536, 227328),
            (9, 0),
            ("h100",),
        )
    )
    registry.register(
        GPUProfile(
            "h100_pcie",
            ("h100-pcie",),
            "sm_90a",
            "h100_pcie",
            PhysicalArchLimits(2048, 32, 65536, 227328),
            (9, 0),
            ("h100",),
        )
    )
    registry.register(
        GPUProfile(
            "a100",
            ("a100_40g", "a100-40g"),
            "sm_80",
            "a100",
            PhysicalArchLimits(2048, 32, 65536, 167936),
            (8, 0),
            ("a100",),
        )
    )
    return registry


DEFAULT_GPU_REGISTRY = _builtins()
