"""Frozen source quantities must select the matching cost implementation."""
from types import SimpleNamespace as NS
import pytest
from conftest import needs_tilelang
from tilesight_for_tilelang.frontend.contracts import Fact
from tilesight_for_tilelang.frontend.dependency.contracts import Event

pytestmark = needs_tilelang


def sealed(module, event):
    from tilesight_for_tilelang.frontend.dependency.contracts import DependencyPlan, Region
    from tilesight_for_tilelang.frontend.dependency.model import seal
    plan = DependencyPlan(regions={'r': Region('r', 'segment', 'source', 'test',
        events={event.event_id: event})}, structure=dict(kind='region', region_ref='r'))
    return seal(module, plan)


def mapped(opcode, kind, effects=(), quantities=(), *, external=None, result_read=None,
           result_dtype='int32', dims=None, transfer=None):
    from test_frontend_s3 import api
    from tilesight_for_tilelang.frontend.work.types import Integral
    from tilesight_for_tilelang.frontend.assembly.operations import bind
    _, t = api()
    operands, storages = [], {}
    for index, mode, identity, scope, dtype in effects:
        storages[identity] = dict(scope=scope, dtype=dtype, shape=(t.IntImm('int32', 16),))
        operands.append(NS(operand_id='op/arg:'+str(index), role='resource', dtype='handle',
            launch_access=Fact('not_applicable'),
            resolved_value=Fact.unresolved('unused'), address=Fact.known(dict(storage_ref=identity,
                address_space=scope, element_dtype=dtype, offsets=(0,), extents=(16,), strides=(1,)))))
    for i, value in enumerate(dims or (), 5):
        operands.append(NS(operand_id='op/arg:'+str(i), role='value_in', dtype='int32',
            resolved_value=Fact.known(t.IntImm('int32', value))))
    profiles = {}
    for i, (metric, value, buffer) in enumerate(quantities):
        scope = storages[buffer]['scope'] if buffer else None
        q = dict(metric=metric, unit='bytes' if metric.endswith('bytes') else 'operations',
                 address_space=scope, access_effect_refs=[('op', metric, buffer)] if buffer else [])
        profiles[str(i)] = dict(quantity=q, integrand=t.IntImm('int64', value), domains=[],
                               unresolved_fields=[], total=Integral('known', value))
    op = NS(semantics=dict(opcode=opcode,kind=kind,effects=[(i,m) for i,m,*_ in effects],
            external_symbol=external,result_read_argument=result_read,transfer=transfer),
            operands=operands,result_specs=({'dtype':result_dtype},),participants=Fact.known({}),
            work=dict(disposition='quantified',unresolved_fields=[]))
    m = NS(operations={'op':op},storages=storages,work_profiles=profiles,symbol_objects={})
    e = Event('event','op','source','ctx',Fact.known({}),(),{},tuple(profiles))
    row, pending = bind(sealed(m,e),e,())
    assert not pending
    return row


def close(row):
    from tilesight_for_tilelang.semantics.scheduling_plan.composition.program_table.contracts import ProgramTable, Region, Pipeline, Launch
    from tilesight_for_tilelang.semantics.scheduling_plan.composition.program_table.normalize import normalize_program
    draft = ProgramTable('test',Region('root','pipeline',pipeline='p'),
        (Pipeline('p',(row.instance_id,),()),),(row,),Launch('main',(('bx',1),),128))
    result = normalize_program(draft)
    assert result.table is not None, result.requirements
    return result


@pytest.mark.parametrize('external,op_class',[('__vmaxu2','max'),('__umulhi','mul_hi_unsigned'),
    ('__vcmpgtu2','gt'),('__vcmpgeu2','ge'),('__vcmpeq2','eq')])
def test_registered_unsigned_external_keeps_cost_class_and_frozen_count(external,op_class):
    row=mapped('tirx.call_extern','compute',quantities=(('integer_ops',64,None),),
               external=external,result_dtype='uint32')
    assert row.name==op_class
    result=close(row)
    primitive=result.table.operations[0].primitive
    assert primitive.count==64
    from tilesight_for_tilelang.semantics.program_binding.dtypes import bind_primitive_dtypes
    assert bind_primitive_dtypes(primitive).compute_dtype=='int32'


@pytest.mark.parametrize('dst_dtype', ('float16', 'uint32'))
def test_packed_external_load_is_one_transfer_without_dtype_conversion(dst_dtype):
    row=mapped('tirx.call_extern','memory',
        ((1,'write','dst','local',dst_dtype),(2,'read','src','global','float16')),
        (('write_bytes',2048,'dst'),('read_bytes',2048,'src')),
        transfer=dict(source_argument=2,destination_argument=1,value_semantics='bitwise'))
    assert row.family=='copy' and [a.buffer for a in row.accesses]==['src','dst']
    result=close(row)
    op,=result.table.operations
    assert op.primitive.kind=='transfer' and op.primitive.bytes==2048
    assert (op.primitive.src_storage,op.primitive.dst_storage)==('global','register')


def test_bitwise_store_has_no_numeric_cast_and_async_copy_keeps_source_direction():
    row=mapped('tirx.call_extern','memory',
        ((1,'write','dst','global','float16'),(2,'read','src','local','uint32')),
        (('write_bytes',128,'dst'),('read_bytes',128,'src')),
        transfer=dict(source_argument=2,destination_argument=1,value_semantics='bitwise'))
    op,=close(row).table.operations
    assert op.primitive.kind=='transfer' and op.primitive.bytes==128
    assert (op.primitive.src_storage,op.primitive.dst_storage)==('register','global')
    row=mapped('tl.ptx_cp_async','memory',
        ((0,'write','dst','shared','float16'),(1,'read','src','global','float16')),
        (('write_bytes',128,'dst'),('read_bytes',128,'src')),
        transfer=dict(source_argument=1,destination_argument=0,completion_protocol='cp_async_group'))
    op,=close(row).table.operations
    assert (op.primitive.src_storage,op.primitive.dst_storage)==('global','smem')
    assert op.primitive.engine=='ldst'


def test_external_scalar_read_uses_existing_read_bytes():
    row=mapped('tirx.call_extern','memory',((1,'read','src','global','float32'),),
        (('read_bytes',256,'src'),),result_read=1,result_dtype='float32')
    assert row.family=='scalar' and row.name=='load'
    assert close(row).table.operations[0].primitive.bytes==256


@pytest.mark.parametrize(('opcode','metric'), (('tl.rng_init','rng_initialization_count'),
                                             ('tl.rng_rand_float','random_sample_count')))
def test_rng_keeps_quantities_and_uses_explicit_existing_zero_cost_policy(opcode, metric):
    row=mapped(opcode,'random',quantities=((metric,128,None),))
    assert row.quantities[0].value==128
    result=close(row)
    assert result.table.operations[0].primitive.kind=='sync'
    assert ('event','rng_cost_ignored_non_dominant') in result.assumptions


def test_atomic_tile_preserves_destination_attribution_and_counts_operand_read_once():
    row=mapped('tl.tileop.atomicadd','memory',
        ((0,'read','src','global','float32'),(1,'read_write','dst','shared','float32')),
        (('read_bytes',64,'dst'),('write_bytes',64,'dst'),('atomic_update_count',16,'dst'),
         ('read_bytes',64,'src')))
    assert row.family=='atomic_tile'
    result=close(row)
    specs=[o.primitive for o in result.table.operations]
    assert [s.kind for s in specs]==['transfer','transfer','scalar','transfer']
    assert [s.bytes for s in specs if s.kind=='transfer']==[64,64,64]
    assert specs[2].count==16


@pytest.mark.parametrize('opcode', ('tl.atomic_add_ret_elem_op','tl.atomic_max_elem_op'))
def test_scalar_atomic_maps_update_kind_without_double_counting(opcode):
    row=mapped(opcode,'memory',((0,'read_write','dst','shared','int32'),),
        (('read_bytes',64,'dst'),('write_bytes',64,'dst'),('atomic_update_count',16,'dst')))
    result=close(row)
    specs=[o.primitive for o in result.table.operations]
    assert [s.kind for s in specs]==['transfer','scalar','transfer']
    assert specs[1].count==16
    assert specs[1].op_class==('max' if opcode=='tl.atomic_max_elem_op' else 'add')


def test_integer_gemm_keeps_integer_work_and_binds_partitioned_tensor_cost():
    row=mapped('tl.tileop.gemm','compute',
        ((0,'read','a','shared','int8'),(1,'read','b','shared','int8'),(2,'read_write','c','local','int32')),
        (('integer_ops',1024,'a'),),dims=(16,16,16))
    assert {q.metric for q in row.quantities}=={'integer_ops'}
    spec=close(row).table.operations[0].primitive
    assert spec.kind=='gemm' and spec.assigned_flops==1024
    assert (spec.m,spec.n,spec.k)==(16,16,16)


def test_scan_reuses_frozen_add_count_instead_of_reconstructing_algorithm():
    row=mapped('tl.tileop.cumsum','memory',
        ((0,'read','src','shared','float32'),(1,'write','dst','shared','float32')),
        (('read_bytes',128,'src'),('write_bytes',128,'dst'),('add_count',129,None)))
    assert row.family=='scan'
    specs=[o.primitive for o in close(row).table.operations]
    assert [s.kind for s in specs]==['transfer','scalar','transfer']
    assert specs[1].count==129 and specs[0].bytes==specs[2].bytes==128
