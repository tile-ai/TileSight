"""Operand contracts from the pinned TileLang lowering, without cost rules."""
import re


def integer(expr):
    return str(getattr(expr, 'dtype', '')) in ('int32', 'uint32', 'int64', 'uint64')


def allreduce_signature(expr):
    # src/transform/lower_thread_allreduce.cc, MakeAllreduce:
    # size, values[size], predicate, destinations[size], reduction axes...
    args = expr.args
    if not args or type(args[0]).__name__ != 'IntImm' or not integer(args[0]):
        return None
    size = int(args[0])
    if size <= 0 or len(args) < 2 + 2 * size or str(args[size + 1].dtype) != 'bool':
        return None
    outputs = list(range(2 + size, 2 + 2 * size))
    for i, pos in enumerate(outputs):
        target = args[pos]
        if type(target).__name__ == 'Cast':
            target = target.value
        if type(target).__name__ != 'BufferLoad' or str(args[pos].dtype) != str(args[1 + i].dtype):
            return None
        # Lowering remaps a scalar result buffer (or stores at [0] for a
        # singleton reduction), rather than honoring arbitrary locator indices.
        if (len(target.indices) != 1 or type(target.indices[0]).__name__ != 'IntImm'
                or int(target.indices[0]) != 0 or len(target.buffer.shape) != 1
                or type(target.buffer.shape[0]).__name__ != 'IntImm' or int(target.buffer.shape[0]) != 1):
            return None
    axes = list(range(2 + 2 * size, len(args)))
    if any(type(args[p]).__name__ not in ('Var', 'IntImm') or not integer(args[p]) for p in axes):
        return None
    return dict(operation='thread_allreduce', scope='specified_thread_axes',
                input_arguments=list(range(1, 1 + size)), output_arguments=outputs,
                predicate_argument=1 + size, axis_arguments=axes,
                false_input_action='reducer_identity', result_distribution='all_participants')


def mma_signature(expr):
    # src/cuda/codegen/codegen_cuda.cc: ptx_mma uses pointer/index pairs.
    args = expr.args
    if len(args) not in (13, 14) or any(type(a).__name__ != 'StringImm' for a in args[:6]):
        return None
    shape = re.fullmatch(r'm([1-9][0-9]*)n([1-9][0-9]*)k([1-9][0-9]*)', str(args[0].value))
    if not shape or any(str(args[p].value) not in ('row', 'col') for p in (1, 2)):
        return None
    if any(str(args[p].dtype) != 'handle' for p in (6, 8, 10)) or any(not integer(args[p]) for p in (7, 9, 11)):
        return None
    if str(args[12].dtype) != 'bool':
        return None
    if len(args) == 14 and (type(args[13]).__name__ != 'StringImm' or str(args[13].value) not in ('xor', 'and')):
        return None
    return dict(scope='warp', shape=tuple(map(int, shape.groups())),
                layouts=tuple(str(args[p].value) for p in (1, 2)),
                precisions=tuple(str(args[p].value) for p in (3, 4, 5)),
                fragments=[dict(pointer_argument=p, index_argument=p + 1, effect=e)
                           for p, e in ((6, 'read'), (8, 'read'), (10, 'read_write'))],
                saturate_argument=12, operator_argument=13 if len(args) == 14 else None)


def wgmma_signature(expr, name):
    """Pinned codegen_cuda.cc SS/RS pointer/descriptor argument layouts."""
    args = expr.args
    shared = name == 'tl.ptx_wgmma_ss'
    if len(args) != (15 if shared else 14):
        return None
    layouts = (1, 2) if shared else (1,)
    types = (3, 4, 5) if shared else (2, 3, 4)
    pointers = (6, 8, 10) if shared else (5, 7, 9)
    scale = 12 if shared else 11
    if (type(args[0]).__name__ != 'StringImm'
            or any(type(args[p]).__name__ != 'StringImm' for p in types)
            or any(str(args[p].dtype) != 'bool' for p in layouts)
            or any(str(args[p].dtype) != 'handle' for p in pointers)
            or any(not integer(args[p+1]) for p in pointers)
            or str(args[scale].dtype) not in ('bool', 'int32', 'uint32')
            or any(str(a.dtype) not in ('bool', 'int32', 'uint32') for a in args[scale+1:])):
        return None
    shape = re.fullmatch(r'm([1-9][0-9]*)n([1-9][0-9]*)k([1-9][0-9]*)', str(args[0].value))
    if not shape:
        return None
    # scale_out=0 overwrites C. Symbolic scale preserves the possible C read.
    c_effect = 'write' if type(args[scale]).__name__ == 'IntImm' and int(args[scale]) == 0 else 'read_write'
    return dict(scope='warpgroup', group_size=128, shape=tuple(map(int, shape.groups())),
                layouts=tuple('k_major' if int(args[p]) else 'mn_major' for p in layouts)
                if all(type(args[p]).__name__ == 'IntImm' for p in layouts) else (),
                precisions=tuple(str(args[p].value) for p in types),
                fragments=[dict(pointer_argument=p, index_argument=p+1, effect=effect,
                                representation='descriptor' if i == 1 or (i == 0 and shared) else 'register',
                                index_unit='descriptor_16_bytes' if i == 1 or (i == 0 and shared) else 'elements')
                           for i, (p, effect) in enumerate(zip(pointers, ('read', 'read', c_effect)))],
                scale_out_argument=scale, operator_argument=None, saturate_argument=None,
                completion_protocol='wgmma_group', implicit_commit=False)
