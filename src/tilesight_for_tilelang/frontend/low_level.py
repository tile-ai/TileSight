"""Pinned low-level instruction signatures; no context or work evaluation."""


def literal(value):
    return int(value) if type(value).__name__ == 'IntImm' else None


def tensor_map_dtype(code):
    # CUDA CUtensorMapDataType. Packed U4/U6 formats require separate geometry;
    # unknown formats remain a consumer gap, never the allocation's dtype.
    return {0: 'uint8', 1: 'uint16', 2: 'uint32', 3: 'int32', 4: 'uint64',
            5: 'int64', 6: 'float16', 7: 'float32', 8: 'float64',
            9: 'bfloat16', 10: 'float32', 11: 'float32', 12: 'float32'}.get(code)


def tma_descriptor(expr):
    args = expr.args
    rank = literal(args[1]) if len(args) > 1 else None
    if (str(expr.dtype) != 'handle' or rank not in range(1, 6)
            or len(args) != 7 + 4 * rank or str(args[2].dtype) != 'handle'
            or any(not str(a.dtype).startswith(('int', 'uint')) for i, a in enumerate(args) if i != 2)):
        return None
    return dict(kind='tma_tensor', address_argument=2, rank=rank, data_type_argument=0,
                shape_arguments=list(range(3, 3+rank)),
                stride_arguments=list(range(3+rank, 3+2*rank)),
                box_arguments=list(range(3+2*rank, 3+3*rank)),
                element_stride_arguments=list(range(3+3*rank, 3+4*rank)))


def stmatrix(expr):
    args = expr.args
    matrices = literal(args[1]) if len(args) > 1 else None
    if (len(args) < 5 or matrices not in (1, 2, 4) or len(args) != matrices + 4
            or literal(args[0]) not in (0, 1) or str(args[2].dtype) != 'handle'
            or any(str(a.dtype) not in ('uint32', 'int32') for a in args[3:-1])
            or type(args[-1]).__name__ != 'StringImm' or str(args[-1].value) != 'm8n8'):
        return None
    return dict(kind='warp_matrix_store', address_argument=2, matrices=matrices,
                shape=(8, 8), element_bits=16, group_size=32,
                transpose=bool(literal(args[0])), value_arguments=list(range(3, 3+matrices)))
