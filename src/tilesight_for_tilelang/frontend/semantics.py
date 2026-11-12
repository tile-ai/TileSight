"""S1 call schema adapter. Reuses vocabulary, never the old pass parsers."""
from ..semantics.operations import (ADDRESS_CALLS, TILE_FAMILIES, _SYNC_CALLS,
                                    COLLECTIVES, REGISTER_CONTROL, pure_value_call)
from ..semantics.call_descriptions import CALL_DESCRIPTIONS


def call_name(expr):
    return str(getattr(expr.op, 'name', expr.op))


def describe(expr):
    name = call_name(expr)
    schema = CALL_DESCRIPTIONS.get(name)
    roles, effects = {}, []
    kind, completion = 'unknown', 'unresolved'
    family = TILE_FAMILIES.get(name, (None,))[0]
    external = str(getattr(expr.args[0], 'value', expr.args[0])) if name == 'tirx.call_extern' and expr.args else None
    # Fixed helper signatures, checked against TileOps v0.1.0 streaming_load.h.
    # Registration says where data flows, not how much time the transfer costs.
    if external in ('tileops::load16', 'tileops::load16_evict_first', 'tileops::load16_evict_last') and len(expr.args) == 3:
        kind, completion = 'memory', 'synchronous'
        roles.update({1: 'address', 2: 'address'})
        effects.extend(((1, 'write'), (2, 'read')))
    elif external in ('__vmaxu2', '__umulhi') and len(expr.args) == 3:
        # CUDA crt/device_functions.h: unsigned scalar arithmetic intrinsics.
        kind, completion = 'compute', 'immediate'
    elif name in ('tl.ieee_frcp', 'tl.ieee_fmaf'):
        kind, completion = 'compute', 'immediate'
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
    elif name in _SYNC_CALLS or name == 'tl.sync_grid' or (schema and schema.category == 'synchronization'):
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
                value_arguments=list(schema.value_arguments) if schema else ([1] if family == 'fill' else []),
                effects=effects, completion=completion,
                memory_effects_unresolved=name == 'tirx.tvm_thread_allreduce',
                protocol={'mechanism': name, 'parameters': 'operands'} if kind == 'synchronization' else None), roles
