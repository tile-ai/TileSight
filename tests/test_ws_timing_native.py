"""Check the actual public semantic schema, independently of scheduling."""
import pytest
pytest.importorskip('tilelang')
from tilesight_for_tilelang import backend
from tilesight_for_tilelang.semantics.model_facts import Operation, Access, Quantity
from tilesight_for_tilelang.semantics.scheduling_plan.composition.program_table.contracts import ProgramTable, Region, Pipeline, Launch
from tilesight_for_tilelang.semantics.scheduling_plan.composition.program_table.normalize import normalize_program
from tilesight_for_tilelang.semantics.program_binding.operations import emit_operations
from tilesight_for_tilelang.semantics.program_binding.regions import build_binding_index


def bind(row):
    body = Region('body','pipeline',pipeline='p')
    table = normalize_program(ProgramTable('test',Region('loop','loop',(body,),trip_count=1),
                         (Pipeline('p',(row.instance_id,),()),),(row,),
                         Launch('main', (('blockIdx.x', 1),), 32))).table
    index = build_binding_index(table)
    bound = emit_operations(table,backend.load().sight,index)
    return bound.operations[row.instance_id]


def test_register_cast_and_predicate_types():
    a = Access('a','register','read','float32',(8,),(0,),(8,),element_bytes=4)
    b = Access('b','register','write','float16',(8,),(0,),(8,),element_bytes=2)
    cast = bind(Operation('cast','s','actor','copy','copy','float32',
        (Quantity('declared_read_bytes','bytes',32,'collective'),Quantity('declared_write_bytes','bytes',16,'collective')), (a,b)))
    assert cast.spec.operands[0].storage_dtype.name == 'fp32'
    assert cast.spec.result.storage_dtype.name == 'fp16'
    assert cast.spec.compute_dtype.name == 'fp16'
    cmp = bind(Operation('cmp','s','actor','scalar','cmp','bool',
        (Quantity('operation_count','operations',32,'scalar'),), attributes=(('input_dtype','float32'),('compute_dtype','float32'))))
    assert cmp.spec.operands[0].storage_dtype.name == 'fp32'
    assert cmp.spec.result.storage_dtype.name == 'bool'
    assert cmp.spec.compute_dtype.name == 'fp32'


def test_gemm_uses_official_tensor_spec():
    a = Access('a','smem','read','float16',(32,8),(0,0),(32,8),element_bytes=2)
    b = Access('b','smem','read','float16',(8,16),(0,0),(8,16),element_bytes=2)
    c = Access('c','register','write','float32',(32,16),(0,0),(32,16),element_bytes=4)
    op = bind(Operation('mma','s','actor','gemm','gemm','float16',
        (Quantity('flops','flops',8192,'collective'),),(a,b,c),attributes=(('m','32'),('n','16'),('k','8'))))
    assert op.spec.family == 'gemm' and op.spec.semantic_flops == 8192
    assert op.spec.engine.name == 'tensor'
