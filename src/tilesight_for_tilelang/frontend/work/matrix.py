"""Warp MMA arithmetic and logical fragment traffic from S1 descriptors."""
from .participants import thread_domain, complete_warp_count


POLICY = 'warp_mma_work/v1'

# Pinned codegen/ptx.cc DTypeFromString names. TF32 occupies 32-bit words;
# integer sub-byte fragments use their packed precision, not pointer dtype.
_PRECISIONS = {}
for _names, _dtype, _bits, _family in [
    (('fp16', 'float16', '.f16'), 'float16', 16, 'float'),
    (('bf16', 'bfloat16'), 'bfloat16', 16, 'float'),
    (('fp32', 'float32', '.f32'), 'float32', 32, 'float'),
    (('tf32', 'tfloat32', 'custom[tfloat32]'), 'float32', 32, 'float'),
    (('fp64', 'float64', '.f64'), 'float64', 64, 'float'),
    (('e4m3', '.e4m3', 'float8_e4m3', 'float8_e4m3fn'), 'float8_e4m3fn', 8, 'float'),
    (('e5m2', '.e5m2', 'float8_e5m2', 'float8_e5m2fn'), 'float8_e5m2', 8, 'float'),
    (('int4', '.s4'), 'int4', 4, 'integer'),
    (('uint4', '.u4'), 'uint4', 4, 'integer'),
    (('int8', '.s8'), 'int8', 8, 'integer'),
    (('uint8', '.u8'), 'uint8', 8, 'integer'),
    (('int32', '.s32'), 'int32', 32, 'integer'),
    (('uint32', '.u32'), 'uint32', 32, 'integer'),
]:
    _PRECISIONS.update({name: (_dtype, _bits, _family) for name in _names})


def matrix_specs(op, module):
    descriptor = op.semantics['matrix_instruction']
    if descriptor.get('operator_argument') is not None or any(p in ('int1', '.b1') for p in descriptor['precisions']):
        return [], ['matrix_binary_work_unregistered']
    precisions = [_PRECISIONS.get(p) for p in descriptor['precisions']]
    if any(p is None for p in precisions) or len({p[2] for p in precisions}) != 1:
        return [], ['matrix_precision_work_unresolved']
    domain = thread_domain(op, module)
    if domain is None:
        return [], ['matrix_thread_domain_unresolved']
    group_size = descriptor.get('group_size', 32)
    warps = complete_warp_count(domain, group_size)
    if warps is None:
        return [], ['matrix_incomplete_warpgroup' if group_size == 128 else 'matrix_incomplete_warp']
    m, n, k = descriptor['shape']
    args = {p.operand_id.rsplit('/', 1)[-1]: p for p in op.operands}
    metadata = dict(rule_ref=POLICY, mma_shape=(m, n, k), mma_layouts=descriptor['layouts'],
                    mma_precisions=descriptor['precisions'], warp_count=warps,
                    group_size=group_size,
                    saturate_operand_ref=args['arg:' + str(descriptor['saturate_argument'])].operand_id
                    if descriptor.get('saturate_argument') is not None else None)
    if descriptor.get('scale_out_argument') is not None:
        operand = args['arg:' + str(descriptor['scale_out_argument'])]
        metadata['rule_choice_inputs'] = (dict(operand_ref=operand.operand_id,
            expression_ref=operand.expr_ref, source_value=operand.resolved_value,
            choice='matrix_accumulator_read_inventory'),)
    metric = 'flops' if precisions[0][2] == 'float' else 'integer_ops'
    specs = [dict(metric=metric, amount=2 * m * n * k * warps,
                  dtype=precisions[2][0], resource_class_hint='tensor_core',
                  work_per_warp=2 * m * n * k, **metadata)]
    for label, elements, fragment, precision in zip(('A', 'B', 'C'), (m * k, k * n, m * n),
                                                   descriptor['fragments'], precisions):
        bits = elements * precision[1]
        if bits % 8:
            return [], ['matrix_fragment_byte_alignment_unresolved']
        operand = args['arg:' + str(fragment['pointer_argument'])]
        address = operand.address.value if isinstance(operand.address.value, dict) else {}
        fields = dict(address=address, fragment=label, fragment_precision=descriptor['precisions'][('A', 'B', 'C').index(label)],
                      fragment_index_operand_ref=args['arg:' + str(fragment['index_argument'])].operand_id,
                      work_per_warp=bits // 8, **metadata)
        # ptx_mma always reads C and writes its result back to C. Buffer
        # allocation extents and fragment-index values do not set its volume.
        for effect in ('read', 'write') if fragment['effect'] == 'read_write' else (fragment['effect'],):
            if label == 'C' and effect == 'read' and descriptor.get('scale_out_argument') is not None:
                scale = args['arg:' + str(descriptor['scale_out_argument'])].resolved_value
                if scale.state == 'known' and type(scale.value).__name__ == 'IntImm' and int(scale.value) == 0:
                    continue
            specs.append(dict(metric=effect + '_bytes', amount=(bits // 8) * warps,
                              dtype=address.get('element_dtype', precision[0]), **fields))
    return specs, []
