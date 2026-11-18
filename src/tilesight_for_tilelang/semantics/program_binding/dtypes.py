"""Translate source dtype spellings at the public TileSight API boundary."""
from dataclasses import replace
import re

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


# Scalar costs are already expressed in scalar-lane operations. This changes
# only the backend cost descriptor, never source value or address semantics.
_INTEGER_COST_CLASSES = frozenset(('add', 'sub', 'mul', 'div', 'min', 'max',
    'compare', 'select', 'cast', 'convert', 'shift_left', 'shift_right',
    'bitwise_and', 'bitwise_or', 'bitwise_xor', 'bitwise_not', 'and', 'or',
    'xor', 'not', 'floor_div', 'mod', 'floordiv', 'floormod',
    'lt', 'le', 'gt', 'ge', 'eq', 'ne', 'shfl_sync', 'shfl_xor_sync',
    'shfl_down_sync', 'shfl_up_sync', 'mul_hi_unsigned'))


def cost_dtype(primitive, dtype):
    translated = _ALIASES.get(dtype, dtype)
    if isinstance(primitive, ScalarComputeSpec):
        vector = re.fullmatch(r'(float16|bfloat16|float32|float64|int32|uint32|int64|uint64)x([2-9][0-9]*|1[0-9]+)', translated)
        if vector:
            translated = vector.group(1)
        if primitive.op_class in _INTEGER_COST_CLASSES:
            translated = {'uint16': 'int16', 'uint32': 'int32', 'uint64': 'int64'}.get(translated, translated)
    return translated


def bind_primitive_dtypes(primitive):
    """Leave source facts intact; unknown spellings retain backend validation."""
    updates = {}
    for field in _FIELDS.get(type(primitive), ()):
        original = getattr(primitive, field)
        translated = cost_dtype(primitive, original)
        if translated != original:
            updates[field] = translated
    return replace(primitive, **updates) if updates else primitive
