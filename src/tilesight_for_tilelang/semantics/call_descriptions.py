"""Descriptive call schemas; not legacy parser admission or hardware pricing.

Pinned TileLang: language/{atomic,scan_op,random,builtin}.py, src/op/{atomic_add,
scan}.cc; TVM s_tir/transform/lower_thread_allreduce.cc::MakeAllreduce.
"""
from dataclasses import dataclass


@dataclass(frozen=True)
class CallDescription:
    category: str
    arities: tuple
    access_roles: tuple = ()
    value_arguments: tuple = ()


CALL_DESCRIPTIONS = {
    'tl.access_ptr': CallDescription('address', (3,), ((0, 'intent'),)),
    'tl.create_tma_descriptor': CallDescription('descriptor', ()),
    'tl.loop_break': CallDescription('control', (0,)),
    'tl.ptx_cp_async_barrier_noinc': CallDescription('synchronization', (1,)),
    'tl.tileop.atomicadd': CallDescription('atomic_tile', (2,), ((0, 'read'), (1, 'read_write')), (0,)),
    'tl.atomic_add_elem_op': CallDescription('atomic_scalar', (2, 3), ((0, 'read_write'),), (1,)),
    'tl.atomic_add_ret_elem_op': CallDescription('atomic_scalar', (2, 3), ((0, 'read_write'),), (1,)),
    'tl.tileop.cumsum': CallDescription('scan', (4,), ((0, 'read'), (1, 'write'))),
    'tl.rng_init': CallDescription('rng_init', (4,)),
    'tl.rng_rand': CallDescription('rng_sample', (0,)),
    'tl.rng_rand_float': CallDescription('rng_sample', (1,)),
    'tirx.tvm_thread_allreduce': CallDescription('allreduce', ()),
    'tirx.call_extern': CallDescription('external', ()),
}
