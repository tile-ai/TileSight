"""TileSight architecture-profile construction and compatibility shims."""

from __future__ import annotations

from types import MethodType
from typing import Any


def _ensure_hopper_pipeline_compat(arch: Any) -> Any:
    if getattr(arch, "core", None) != "H100":
        return arch
    shims: list[str] = []

    def get_tensor_core_minimum_ptx(
        _self: Any, bytes: float = 2
    ) -> tuple[int, int, int]:
        shapes = {4: (8, 8, 8), 2: (8, 8, 16), 1: (8, 8, 32), 0.5: (8, 8, 64)}
        try:
            return shapes[bytes]
        except KeyError as error:
            raise ValueError("bytes must be 4, 2, 1, or 0.5") from error

    if not hasattr(arch, "get_tensor_core_minimum_ptx"):
        arch.get_tensor_core_minimum_ptx = MethodType(get_tensor_core_minimum_ptx, arch)
        shims.append("hopper_tensor_core_minimum_ptx")
    if not hasattr(arch, "ddr_wave_bytes"):
        arch.ddr_wave_bytes = 8196
        shims.append("hopper_ddr_wave_bytes")
    if not hasattr(arch, "apply_dram_wave_quantization"):
        arch.apply_dram_wave_quantization = False
        shims.append("hopper_disable_dram_wave_quantization")
    if shims:
        arch.tilesight_compat_shims = tuple(shims)
    return arch


def make_tilesight_arch(name: str, calibration: str = "microbench") -> Any:
    """Construct a calibrated TileSight architecture profile by stable name."""

    normalized = name.lower().replace("-", "_")
    if normalized in {"a100", "a100_40g"}:
        from tilesight.arch import A100

        arch = A100()
    elif normalized in {"h200", "h200_sxm", "h200_nvl"}:
        from tilesight.arch import H200_SXM

        arch = H200_SXM()
    elif normalized == "h100_pcie":
        from tilesight.arch import H100_PCIE

        arch = H100_PCIE()
    elif normalized == "h100_sxm":
        from tilesight.arch import H100_SXM

        arch = H100_SXM()
    elif normalized == "h100":
        from tilesight.arch import H100

        arch = H100()
    else:
        raise ValueError(f"Unsupported TileSight architecture profile: {name}")
    method = getattr(arch, f"set_to_{calibration}", None)
    if method is None:
        raise ValueError(f"Architecture {name} has no {calibration!r} calibration")
    result = method()
    return _ensure_hopper_pipeline_compat(result if result is not None else arch)
