"""S1 call schema adapter. Reuses vocabulary, never the old pass parsers."""
from ..semantics.operations import (ADDRESS_CALLS, TILE_FAMILIES, _SYNC_CALLS,
                                    COLLECTIVES, REGISTER_CONTROL, pure_value_call)
from ..semantics.call_descriptions import CALL_DESCRIPTIONS


def call_name(expr):
    return str(getattr(expr.op, 'name', expr.op))


def scalar_math_signature(expr, name, external):
    """Pinned TileLang math_intrinsics.py and CUDA __fdividef signatures.

    These are value/effect descriptions, not S5 work or throughput rules.
    Packed min/max preserve both lanes; they are not scalarized here.
    """
    args, dtype = expr.args, str(expr.dtype)
    if name == 'tl.fast_rcp':
        return len(args) == 1 and dtype in ('float16', 'bfloat16', 'float32', 'float64') and str(args[0].dtype) == dtype
    if name == 'tl.ieee_fdiv':
        return (len(args) == 3 and dtype in ('float16', 'bfloat16', 'float32', 'float64')
                and all(str(a.dtype) == dtype for a in args[:2])
                and type(args[2]).__name__ == 'StringImm' and str(args[2].value) in ('rn', 'rz', 'ru', 'rd'))
    if name in ('tl.min2', 'tl.max2'):
        return (len(args) == 2 and dtype in ('float16x2', 'bfloat16x2', 'float32x2')
                and all(str(a.dtype) == dtype for a in args))
    if external == '__fdividef':
        return len(args) == 3 and dtype == 'float32' and all(str(a.dtype) == dtype for a in args[1:])
    return False


def describe(expr):
    name = call_name(expr)
    schema = CALL_DESCRIPTIONS.get(name)
    roles, effects = {}, []
    kind, completion = 'unknown', 'unresolved'
    family = TILE_FAMILIES.get(name, (None,))[0]
    external = str(getattr(expr.args[0], 'value', expr.args[0])) if name == 'tirx.call_extern' and expr.args else None
    result_read = None
    transfer = None
    # Fixed helper signatures, checked against TileOps v0.1.0 streaming_load.h.
    # Registration says where data flows, not how much time the transfer costs.
    if external in ('tileops::load16', 'tileops::load16_evict_first', 'tileops::load16_evict_last') and len(expr.args) == 3:
        kind, completion = 'memory', 'synchronous'
        roles.update({1: 'address', 2: 'address'})
        effects.extend(((1, 'write'), (2, 'read')))
    elif (external in ('tileops::load_evict_first', 'tileops::load_evict_last', 'tileops::load_f32_evict_last')
          and len(expr.args) == 2 and str(expr.dtype) in ('float16', 'bfloat16', 'float32', 'int16', 'uint16', 'int32', 'uint32')
          and (external != 'tileops::load_f32_evict_last' or str(expr.dtype) == 'float32')):
        kind, completion = 'memory', 'synchronous'
        roles[1] = 'address'
        effects.append((1, 'read'))
        result_read = 1
    elif external == 'tileops::cluster_load_u32' and len(expr.args) == 3:
        kind, completion = 'memory', 'synchronous'
        roles.update({1: 'address', 2: 'peer_cta'})
        effects.append((1, 'read'))
    elif external in ('__vmaxu2', '__umulhi', '__vcmpgtu2') and len(expr.args) == 3:
        # CUDA crt/device_functions.h: unsigned scalar arithmetic intrinsics.
        kind, completion = 'compute', 'immediate'
    elif scalar_math_signature(expr, name, external):
        kind, completion = 'compute', 'immediate'
    elif (name == 'tl.ptx_cp_async' and len(expr.args) in (3, 4)
          and all(str(a.dtype) == 'handle' for a in expr.args[:2])
          and str(expr.args[2].dtype) in ('int32', 'uint32', 'int64', 'uint64')
          and (len(expr.args) == 3 or str(expr.args[3].dtype) == 'bool')):
        # language/tir/op.py: dst, src, logical element count, optional predicate.
        # A false predicate zero-fills dst; it does NOT suppress its write.
        kind, completion = 'memory', 'asynchronous'
        roles.update({0: 'address', 1: 'address'})
        effects.extend(((0, 'write'), (1, 'read')))
        transfer = dict(destination_argument=0, source_argument=1, count_argument=2,
                        count_unit='elements', source_predicate_argument=3 if len(expr.args) == 4 else None,
                        false_source_action='zero_fill_destination', completion_protocol='cp_async_group')
    elif (name == 'tl.atomic_max_elem_op' and len(expr.args) in (2, 3)
          and str(expr.args[0].dtype) == 'handle'
          and str(expr.args[1].dtype) in ('int32', 'uint32', 'int64', 'uint64', 'float32', 'float64')
          and (len(expr.args) == 2 or str(expr.args[2].dtype) in ('int32', 'uint32'))):
        # src/cuda/codegen/codegen_cuda.cc: AtomicMax(dst, value[, order]).
        kind, completion = 'memory', 'synchronous'
        roles[0] = 'address'
        effects.append((0, 'read_write'))
    elif name in ('tl.ieee_frcp', 'tl.ieee_fmaf'):
        kind, completion = 'compute', 'immediate'
    elif name == 'tl.block_rank_in_cluster' and len(expr.args) == 0:
        kind, completion = 'coordinate', 'immediate'
    elif name in ADDRESS_CALLS or (schema and schema.category in ('address', 'descriptor')):
        kind, completion = 'address', 'immediate'
        roles[0 if name != 'tirx.tvm_access_ptr' else 1] = 'address'
    elif family:
        kind, completion = ('memory' if family == 'copy' else 'compute'), 'unresolved'
        accesses = {'copy': ((0, 'read'), (1, 'write')),
                    'gemm': ((0, 'read'), (1, 'read'), (2, 'read_write')),
                    'fill': ((0, 'write'),), 'reduce': ((0, 'read'), (1, 'write'))}[family]
        for index, effect in accesses:
            roles[index] = 'address'
            effects.append((index, effect))
    elif name in REGISTER_CONTROL:
        kind, completion = 'control', 'immediate'
    elif name in _SYNC_CALLS or name in ('tl.sync_grid', 'tl.cluster_sync', 'tl.cluster_arrive',
                                       'tl.cluster_arrive_relaxed', 'tl.cluster_wait') or (schema and schema.category == 'synchronization'):
        kind, completion = 'synchronization', 'unresolved'
        if name in ('tl.mbarrier_wait_parity', 'tl.mbarrier_expect_tx', 'tl.mbarrier_arrive',
                    'tirx.ptx_arrive_barrier', 'tl.ptx_arrive_barrier',
                    'tirx.ptx_arrive_barrier_expect_tx', 'tl.ptx_cp_async_barrier_noinc'):
            roles[0] = 'resource'
    elif name in COLLECTIVES or (schema and schema.category == 'allreduce'):
        kind, completion = 'collective', 'synchronous'
    elif schema and schema.category in ('atomic_tile', 'atomic_scalar', 'scan'):
        kind, completion = 'memory' if schema.category.startswith('atomic') else 'compute', 'synchronous'
        for index, effect in schema.access_roles:
            roles[index] = 'address'
            effects.append((index, effect))
    elif schema and schema.category == 'control':
        kind, completion = 'control', 'immediate'
    elif pure_value_call(name):
        kind, completion = 'compute', 'immediate'
    return dict(kind=kind, opcode=name, rule_ref='frontend-call-schema/v1:' + name,
                external_symbol=external,
                result_read_argument=result_read,
                transfer=transfer,
                result_value_arguments=[1] if name in COLLECTIVES else None,
                remote_memory={'scope': 'cluster_shared', 'address_argument': 1, 'peer_argument': 2,
                               'element_bytes': 4} if external == 'tileops::cluster_load_u32' else None,
                value_arguments=([2, 3] if transfer and len(expr.args) == 4 else [2] if transfer else
                                 [1] if name == 'tl.atomic_max_elem_op' and effects else
                                 list(schema.value_arguments) if schema else ([1] if family == 'fill' else [])),
                effects=effects, completion=completion,
                memory_effects_unresolved=name == 'tirx.tvm_thread_allreduce',
                protocol={'mechanism': name, 'parameters': 'operands'} if kind == 'synchronization' else None), roles
