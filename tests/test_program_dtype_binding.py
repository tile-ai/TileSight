"""Exercise FP8 spelling conversion against the pinned public backend schema."""
from dataclasses import asdict, replace
import json
from types import SimpleNamespace as NS

import pytest
from conftest import needs_tilesight

from tilesight_for_tilelang.semantics.scheduling_plan.composition.program_table.contracts import (
    ScalarComputeSpec, GemmComputeSpec, ReductionComputeSpec, PrimitiveOperation)


def primitive(kind, dtype):
    if kind == 'scalar':
        return ScalarComputeSpec('cast', 'cuda', dtype, 'float32', dtype, 32., 0., 1.)
    if kind == 'reduction':
        return ReductionComputeSpec('sum', 0, (32,), (1,), dtype, 'float32',
                                    'float32', 'float32', 'add', 31., 'cuda', 1., 1., 32)
    return GemmComputeSpec(16, 16, 32, 1, dtype, dtype, 'float32', dtype, 'float32',
                           assigned_flops=8192. if kind == 'partitioned_gemm' else None)


@needs_tilesight
@pytest.mark.parametrize('kind', ('scalar', 'reduction', 'gemm', 'partitioned_gemm'))
@pytest.mark.parametrize(('dtype', 'canonical'), (
    ('float8_e4m3fn', 'fp8_e4m3'), ('float8_e4m3', 'fp8_e4m3'),
    ('float8_e5m2', 'fp8_e5m2'), ('fp8_e4m3', 'fp8_e4m3')))
def test_fp8_emission_keeps_source_facts_and_independent_compute_types(kind, dtype, canonical):
    from tilesight_for_tilelang.backend import load
    from tilesight_for_tilelang.semantics.program_binding.operations import emit_operations
    sight = load().sight
    source = primitive(kind, dtype)
    before = asdict(source)
    table = NS(operations=(PrimitiveOperation('operation', 'source', 'actor', source),))
    emitted = emit_operations(table, sight, NS()).operations['operation']
    encoded = json.dumps(asdict(emitted.spec))
    assert canonical in encoded
    assert 'float8_' not in encoded
    assert 'fp32' in encoded
    assert asdict(source) == before
    if kind == 'gemm':
        assert emitted.spec.accumulation_dtype.name == 'fp32'
    else:
        assert emitted.spec.work_items[0].count == (
            31. if kind == 'reduction' else 4096. if kind == 'partitioned_gemm' else 32.)


@needs_tilesight
def test_unknown_fp8_format_is_not_silently_coerced():
    from tilesight_for_tilelang.backend import load
    from tilesight_for_tilelang.semantics.program_binding.operations import emit_operations
    from tilesight_for_tilelang.semantics.program_binding.dtypes import bind_primitive_dtypes
    sight = load().sight
    from tilesight.modeling.errors import ModelingValidationError
    source = replace(primitive('scalar', 'float8_e4m3fn'), input_dtype='float8_e4m3fnuz')
    assert bind_primitive_dtypes(source).input_dtype == 'float8_e4m3fnuz'
    table = NS(operations=(PrimitiveOperation('operation', 'source', 'actor', source),))
    with pytest.raises(ModelingValidationError, match='float8_e4m3fnuz'):
        emit_operations(table, sight, NS())


@needs_tilesight
@pytest.mark.parametrize('dtype,op_class,canonical', [
    ('float32x2', 'mul', 'fp32'), ('uint32', 'shift_right', 'int32')])
def test_scalar_cost_dtype_preserves_lane_count_and_source(dtype, op_class, canonical):
    from tilesight_for_tilelang.backend import load
    from tilesight_for_tilelang.semantics.program_binding.operations import emit_operations
    source = ScalarComputeSpec(op_class, 'cuda', dtype, dtype, dtype, 512., 0., 1.)
    table = NS(operations=(PrimitiveOperation('operation', 'source', 'actor', source),))
    emitted = emit_operations(table, load().sight, NS()).operations['operation']
    assert emitted.spec.work_items[0].count == 512.
    assert emitted.spec.work_items[0].dtype.name == canonical
    assert source.compute_dtype == dtype


def test_unsigned_unknown_cost_class_is_not_silently_remapped():
    from tilesight_for_tilelang.semantics.program_binding.dtypes import bind_primitive_dtypes
    source = ScalarComputeSpec('unknown', 'cuda', 'uint32', 'uint32', 'uint32', 1., 0., 1.)
    assert bind_primitive_dtypes(source) == source
