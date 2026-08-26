"""Optional CUDA-device identity queries used for validation, not semantics."""

from __future__ import annotations

from .errors import diagnostic_from_exception
from .models import DeviceInfo, Diagnostic


def query_cuda_device(ordinal: int = 0) -> tuple[DeviceInfo | None, tuple[Diagnostic, ...]]:
    try:
        import torch
    except Exception as exc:
        return None, (
            diagnostic_from_exception(
                exc,
                code="DEVICE_QUERY_BACKEND_UNAVAILABLE",
                boundary="cuda.device_query",
                severity="error",
                message="PyTorch CUDA query backend is unavailable",
                category="environment",
                stage="physical",
            ),
        )
    try:
        if not torch.cuda.is_available():
            raise RuntimeError("torch.cuda.is_available() is false")
        count = int(torch.cuda.device_count())
        if ordinal < 0 or ordinal >= count:
            raise ValueError(f"device ordinal {ordinal} is outside [0, {count})")
        properties = torch.cuda.get_device_properties(ordinal)
        uuid = getattr(properties, "uuid", None)
        return DeviceInfo(
            ordinal=ordinal,
            name=str(properties.name),
            compute_capability=(int(properties.major), int(properties.minor)),
            sm_count=int(properties.multi_processor_count),
            total_memory_bytes=int(properties.total_memory),
            uuid=None if uuid is None else str(uuid),
            driver_version=None,
        ), ()
    except KeyboardInterrupt:
        raise
    except Exception as exc:
        return None, (
            diagnostic_from_exception(
                exc,
                code="DEVICE_QUERY_FAILED",
                boundary="cuda.device_query",
                severity="error",
                message="CUDA device query failed",
                category="environment",
                stage="physical",
            ),
        )
