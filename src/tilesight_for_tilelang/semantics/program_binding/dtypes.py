"""Translate source dtype spellings at the public TileSight API boundary."""
from dataclasses import replace

from ..scheduling_plan.composition.program_table.contracts import (
    ScalarComputeSpec, GemmComputeSpec, ReductionComputeSpec)


_ALIASES = {
    'float8_e4m3': 'fp8_e4m3',
    'float8_e4m3fn': 'fp8_e4m3',
    'float8_e5m2': 'fp8_e5m2',
}

_FIELDS = {
    ScalarComputeSpec: ('input_dtype', 'compute_dtype', 'result_dtype'),
    GemmComputeSpec: ('a_dtype', 'b_dtype', 'result_dtype', 'compute_dtype',
                      'accumulation_dtype'),
    ReductionComputeSpec: ('input_dtype', 'output_dtype', 'compute_dtype',
                           'accumulation_dtype'),
}


def bind_primitive_dtypes(primitive):
    """Leave source facts intact; unknown spellings retain backend validation."""
    updates = {}
    for field in _FIELDS.get(type(primitive), ()):
        original = getattr(primitive, field)
        translated = _ALIASES.get(original, original)
        if translated != original:
            updates[field] = translated
    return replace(primitive, **updates) if updates else primitive
