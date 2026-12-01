"""S1 call schema adapter. Reuses vocabulary, never the old pass parsers."""
from ..semantics.operations import (ADDRESS_CALLS, TILE_FAMILIES, _SYNC_CALLS,
                                    COLLECTIVES, REGISTER_CONTROL, pure_value_call)
from ..semantics.call_descriptions import CALL_DESCRIPTIONS
from .intrinsics import allreduce_signature, mma_signature, wgmma_signature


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
    if name in ('tl.ieee_fdiv', 'tl.ieee_add', 'tl.ieee_mul'):
        return (len(args) == 3 and dtype in ('float16', 'bfloat16', 'float32', 'float64')
                and all(str(a.dtype) == dtype for a in args[:2])
                and type(args[2]).__name__ == 'StringImm' and str(args[2].value) in ('rn', 'rz', 'ru', 'rd'))
    if name in ('tl.min2', 'tl.max2', 'tl.abs2', 'tl.mul2'):
        return (len(args) == (1 if name == 'tl.abs2' else 2) and dtype in ('float16x2', 'bfloat16x2', 'float32x2')
                and all(str(a.dtype) == dtype for a in args))
    if external == '__fdividef':
        return len(args) == 3 and dtype == 'float32' and all(str(a.dtype) == dtype for a in args[1:])
    return False


def rng_state_description(expr, name):
    """Implicit per-thread curand state, never an arbitrary buffer write.

    State identity is supplied by the lowering's rng_init occurrence. Sampling
    advances that state; neither the seed nor constant arguments make a sample
    a statically evaluated/pure expression. S3 records this contract only.
    """
    args, dtype = expr.args, str(expr.dtype)
    init = name == 'tl.rng_init'
    valid = (init and len(args) == 4 and dtype in ('void', '')
             and all(str(a.dtype) in ('int32', 'uint32', 'int64', 'uint64') for a in args[:3])
             and type(args[3]).__name__ == 'StringImm'
             and str(args[3].value) in ('curandStateMRG32k3a_t', 'curandStatePhilox4_32_10_t', 'curandStateXORWOW_t'))
    valid |= name == 'tl.rng_rand' and len(args) == 0 and dtype == 'uint32'
    valid |= (name == 'tl.rng_rand_float' and len(args) == 1 and dtype in ('float32', 'float64')
              and type(args[0]).__name__ == 'StringImm' and str(args[0].value) in ('uniform', 'normal'))
    if not valid:
        return None
    return dict(resource='curand_state', scope='physical_thread', action='initialize' if init else 'sample',
                access='write' if init else 'read_write', identity='initialization_occurrence' if init else 'lowering_selected_initialization',
                generator=str(args[3].value) if init else None)


def describe(expr):
    name = call_name(expr)
    schema = CALL_DESCRIPTIONS.get(name)
    roles, effects = {}, []
    kind, completion = 'unknown', 'unresolved'
    family = TILE_FAMILIES.get(name, (None,))[0]
    external = str(getattr(expr.args[0], 'value', expr.args[0])) if name == 'tirx.call_extern' and expr.args else None
    result_read = None
    transfer = None
    implicit_state = rng_state_description(expr, name)
    collective = None
    mma = None
    memory_effects_unresolved = False
    value_arguments = None
    descriptor = None
    memory_instruction = None
    thread_election = None
    protocol = None
    # Pointer-use facts, not register-allocation or memory-cost predictions.
    # Absence is unknown. Derived addresses retain their downstream users.
    pointer_uses = {}
    # Fixed compiler markers, not arbitrary extern calls. The pinned
    # TileOps warp_uniform.h helper is empty; register annotations configure
    # lowering and neither read nor write tensor storage.
    compiler_marker = ((external == 'tileops::uniform_wgmma_bases' and len(expr.args) == 1)
        or (name in ('tl.annotate_producer_reg_dealloc', 'tl.annotate_consumer_reg_alloc')
            and len(expr.args) == 1 and str(expr.args[0].dtype) in ('int32', 'uint32')))
    # Fixed helper signatures, checked against TileOps v0.1.0 streaming_load.h.
    # Registration says where data flows, not how much time the transfer costs.
    if compiler_marker:
        kind, completion = 'control', 'immediate'
        value_arguments = [] if external else [0]
    elif (name == 'tl.tl_shuffle_elect' and len(expr.args) == 1
          and str(expr.dtype) == 'bool' and type(expr.args[0]).__name__ == 'IntImm'
          and int(expr.args[0]) >= 0):
        # intrin.h: elect_one_sync in each eligible warp. This is physical
        # membership, not runtime tensor data, and has no storage mutation.
        kind, completion = 'coordinate', 'immediate'
        extent = int(expr.args[0])
        thread_election = dict(group_threads=extent, eligible_warp_stride=(extent+31)//32 if extent else None,
                               first_cta_warp_only=extent == 0, elected_count_per_active_warp=1,
                               lane_identity='unspecified_active_lane')
        value_arguments = [0]
    elif name == 'tl.create_tma_descriptor':
        from .low_level import tma_descriptor
        descriptor = tma_descriptor(expr)
        # Descriptor construction has no tensor read/write, even when its
        # signature is unsupported. Address consumers retain that local gap.
        kind, completion = 'address', 'immediate'
        value_arguments = []
        if descriptor:
            roles[2] = 'address'
            value_arguments = [i for i in range(len(expr.args)) if i != 2]
    elif (name == 'tl.tma_load' and 5 <= len(expr.args) <= 9
          and str(expr.args[0].dtype) == 'handle' and str(expr.args[2].dtype) == 'handle'
          and str(expr.args[1].dtype) in ('uint64', 'handle')
          and all(str(a.dtype) in ('int32', 'uint32') for a in expr.args[3:])):
        kind, completion = 'memory', 'asynchronous'
        roles.update({0: 'address', 1: 'resource', 2: 'address'})
        effects.extend(((0, 'read'), (2, 'write')))
        value_arguments = list(range(3, len(expr.args)))
        transfer = dict(source_argument=0, destination_argument=2,
                        count_region_argument=0, basis='scalar_invocation',
                        barrier_argument=1, transaction_region_argument=0,
                        value_semantics='bitwise',
                        address_transform='tma_tensor_map', completion_protocol='mbarrier',
                        descriptor_rank=len(expr.args)-4, engine='tma',
                        cost_policy='tma_tensor_map/descriptor_box_per_issuer/v1')
    elif (name == 'tl.tma_store' and 5 <= len(expr.args) <= 9
          and all(str(a.dtype) == 'handle' for a in expr.args[:2])
          and all(str(a.dtype) in ('int32', 'uint32') for a in expr.args[2:])
          and type(expr.args[-2]).__name__ == 'IntImm' and int(expr.args[-2]) == 0):
        # codegen_cuda.cc: descriptor, shared pointer, rank coordinates,
        # reduction flag, eviction policy. Reduction stores are a distinct
        # read/modify/write operation and are not ordinary copy semantics.
        kind, completion = 'memory', 'asynchronous'
        roles.update({0: 'address', 1: 'address'})
        effects.extend(((1, 'read'), (0, 'write')))
        value_arguments = list(range(2, len(expr.args)))
        transfer = dict(source_argument=1, destination_argument=0,
                        count_region_argument=0, transaction_region_argument=0,
                        basis='scalar_invocation', value_semantics='bitwise',
                        address_transform='tma_tensor_map', completion_protocol='tma_store_group',
                        descriptor_rank=len(expr.args)-4, engine='tma',
                        cost_policy='tma_tensor_map/descriptor_box_per_issuer/v1')
    elif name == 'tl.tma_store_arrive' and not expr.args:
        kind, completion = 'synchronization', 'immediate'
        protocol = dict(mechanism='tma_store_group', action='commit', implicit_commit=False)
    elif (name == 'tl.tma_store_wait' and len(expr.args) in (1, 2)
          and str(expr.args[0].dtype) in ('int32', 'uint32')
          and (len(expr.args) == 1 or str(expr.args[1].dtype) == 'bool')):
        kind, completion = 'synchronization', 'synchronous'
        value_arguments = list(range(len(expr.args)))
        protocol = dict(mechanism='tma_store_group', action='wait', count_argument=0,
                        read_argument=1 if len(expr.args) == 2 else None, default_read=True)
    elif name == 'tl.ptx_stmatrix':
        from .low_level import stmatrix
        memory_instruction = stmatrix(expr)
        if memory_instruction:
            kind, completion = 'memory', 'synchronous'
            roles[2] = 'address'
            effects.append((2, 'write'))
            value_arguments = memory_instruction['value_arguments']
    elif (name == 'tl.tileop.im2col' and len(expr.args) == 9
          and all(str(a.dtype) == 'handle' for a in expr.args[:2])
          and all(str(a.dtype) == 'int32' for a in expr.args[2:])):
        # cuda/op/copy.cc Im2Col::Lower: global NHWC gather into one shared
        # tile. A supplied barrier leaves completion to the caller; otherwise
        # lowering allocates a barrier and inserts its own wait.
        annotations = getattr(expr, 'annotations', None) or {}
        managed = any(str(k) == 'barrier' for k in annotations)
        kind, completion = 'memory', 'asynchronous' if managed else 'synchronous'
        roles.update({0: 'address', 1: 'address'})
        effects.extend(((0, 'read'), (1, 'write')))
        value_arguments = list(range(2, 9))
        transfer = dict(source_argument=0, destination_argument=1,
                        count_region_argument=1, count_region_trailing_dims=2,
                        basis='tile_invocation', address_transform='im2col',
                        completion_protocol='mbarrier' if managed else None,
                        engine='tma', cost_policy='im2col/full_destination_tile_bytes/v1')
    elif (name in ('tl.initialize_wgmma_descriptor', 'tl.increase_descriptor_offset')
          and len(expr.args) == (5 if name == 'tl.initialize_wgmma_descriptor' else 2)
          and type(expr.args[0]).__name__ == 'BufferLoad' and str(expr.args[0].dtype) == 'uint64'
          and str(expr.dtype) == 'handle'
          and (str(expr.args[1].dtype) == 'handle' and all(str(a.dtype) == 'int32' for a in expr.args[2:])
               if name == 'tl.initialize_wgmma_descriptor' else str(expr.args[1].dtype) == 'int32')):
        # builtin.py + codegen_cuda.cc: mutate only the descriptor register.
        # The encoded shared address is a locator, not a shared-memory read.
        initialize = name == 'tl.initialize_wgmma_descriptor'
        kind, completion = 'control', 'immediate'
        roles[0] = 'address'
        effects.append((0, 'write' if initialize else 'read_write'))
        if initialize:
            roles[1] = 'address'
        value_arguments = [2, 3, 4] if initialize else [1]
        descriptor = dict(kind='wgmma_shared', action='initialize' if initialize else 'advance',
                          destination_argument=0, address_argument=1 if initialize else None,
                          offset_argument=None if initialize else 1, offset_unit='bytes')
    elif (name == 'tl.pack_b16' and len(expr.args) == 2 and str(expr.dtype) == 'uint32'
          and all(str(a.dtype) == 'float16' for a in expr.args)):
        # __pack_half2 preserves the two half bit patterns, like reinterpret.
        kind, completion = 'control', 'immediate'
        value_arguments = [0, 1]
    elif (external == 'tileops::w4a16_dequant_word' and len(expr.args) == 5
          and str(expr.dtype) == 'float16'
          and [str(a.dtype) for a in expr.args[1:]] == ['uint32', 'float16', 'int32', 'int32']):
        # Pinned w4a16_decode_helper.h: value-only packed extraction/subtraction.
        # Reads of word/bias belong to their operand operations, not this call.
        kind, completion = 'compute', 'immediate'
        value_arguments = [1, 2, 3, 4]
    elif external in ('tileops::load16', 'tileops::load16_evict_first', 'tileops::load16_evict_last', 'tileops::store16') and len(expr.args) == 3 and all(str(a.dtype) == 'handle' for a in expr.args[1:]):
        kind, completion = 'memory', 'synchronous'
        roles.update({1: 'address', 2: 'address'})
        effects.extend(((1, 'write'), (2, 'read')))
        transfer = dict(destination_argument=1, source_argument=2, byte_count=16,
                        value_semantics='bitwise', completion_protocol=None)
        # streaming_load.h / top_k_mask_helper.h: synchronous read/copy/write;
        # neither pointer is stored, returned, or used after the call returns.
        pointer_uses = {1: 'borrow_until_return', 2: 'borrow_until_return'}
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
    elif external in ('__vmaxu2', '__umulhi', '__vcmpgtu2', '__vcmpgeu2', '__vcmpeq2') and len(expr.args) == 3 and str(expr.dtype) == 'uint32' and all(str(a.dtype) == 'uint32' for a in expr.args[1:]):
        # CUDA crt/device_functions.h: unsigned scalar arithmetic intrinsics.
        kind, completion = 'compute', 'immediate'
        value_arguments = [1, 2]
    elif name == 'tirx.tvm_thread_allreduce':
        collective = allreduce_signature(expr)
        kind, completion = 'collective', 'synchronous'
        memory_effects_unresolved = collective is None
        if collective:
            roles.update({p: 'address' for p in collective['output_arguments']})
            roles.update({p: 'reduction_axis' for p in collective['axis_arguments']})
            effects.extend((p, 'write') for p in collective['output_arguments'])
            value_arguments = collective['input_arguments'] + [collective['predicate_argument']]
    elif name in ('tl.ptx_wgmma_ss', 'tl.ptx_wgmma_rs'):
        mma = wgmma_signature(expr, name)
        if mma:
            kind, completion = 'compute', 'asynchronous'
            roles.update({f['pointer_argument']: 'address' for f in mma['fragments']})
            effects.extend((f['pointer_argument'], f['effect']) for f in mma['fragments'])
            value_arguments = [f['index_argument'] for f in mma['fragments']] + list(range(mma['scale_out_argument'], len(expr.args)))
    elif name == 'tirx.ptx_mma':
        mma = mma_signature(expr)
        if mma:
            kind, completion = 'compute', 'synchronous'
            roles.update({p: 'address' for p in (6, 8, 10)})
            effects.extend(((6, 'read'), (8, 'read'), (10, 'read_write')))
            value_arguments = [7, 9, 11, 12]
    elif scalar_math_signature(expr, name, external):
        kind, completion = 'compute', 'immediate'
    elif implicit_state:
        kind, completion = 'random', 'synchronous'
    elif (name == 'tl.warp_reduce_max' and len(expr.args) == 1
          and str(expr.dtype) in ('float32', 'int32', 'uint32')
          and str(expr.args[0].dtype) == str(expr.dtype)):
        kind, completion = 'collective', 'synchronous'
        collective = dict(operation='max', scope='warp', input_argument=0, result_distribution='all_lanes')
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
        if name in ('tirx.address_of', 'tir.address_of') and len(expr.args) == 1:
            pointer_uses = {0: 'derive_address'}
    elif family:
        kind, completion = ('memory' if family == 'copy' else 'compute'), 'unresolved'
        if name in ('tl.tileop.tma_copy', 'tl.tileop.wgmma_gemm'):
            completion = 'asynchronous'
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
                tile_family=family,
                annotations={str(k): v for k, v in (getattr(expr, 'annotations', None) or {}).items()},
                external_symbol=external,
                result_read_argument=result_read,
                transfer=transfer,
                descriptor=descriptor,
                memory_instruction=memory_instruction,
                thread_election=thread_election,
                implicit_state=implicit_state,
                collective=collective,
                matrix_instruction=mma,
                result_value_arguments=(collective.get('input_arguments', [0]) if collective else [1] if name in COLLECTIVES else None),
                remote_memory={'scope': 'cluster_shared', 'address_argument': 1, 'peer_argument': 2,
                               'element_bytes': 4} if external == 'tileops::cluster_load_u32' else None,
                value_arguments=(value_arguments if value_arguments is not None else
                                 [] if transfer and 'byte_count' in transfer else
                                 [2, 3] if transfer and len(expr.args) == 4 else [2] if transfer else
                                 [1] if name == 'tl.atomic_max_elem_op' and effects else
                                 list(schema.value_arguments) if schema else ([1] if family == 'fill' else [])),
                effects=effects, completion=completion,
                pointer_uses=tuple((index, use) for index, use in sorted(pointer_uses.items())),
                memory_effects_unresolved=memory_effects_unresolved,
                protocol=protocol or ({'mechanism': name, 'parameters': 'operands'} if kind == 'synchronization' else None)), roles
