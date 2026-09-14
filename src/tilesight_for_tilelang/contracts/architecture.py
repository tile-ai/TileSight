"""Source-model architecture capacity limits; no compiled artifact extraction."""
from dataclasses import dataclass

@dataclass(frozen=True)
class PhysicalArchLimits:
    """Limits used by the static occupancy fallback.

    These are architecture inputs, not facts inferred from CUDA source.
    Register/shared-memory allocation granularities may make the fallback less
    precise than a compiled-function occupancy query.
    """

    max_threads_per_sm: int
    max_ctas_per_sm: int
    registers_per_sm: int
    shared_memory_bytes_per_sm: int
