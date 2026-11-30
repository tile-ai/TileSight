"""H200 integer cost classes, calibrated independently of kernel timings.

Units match ScalarWorkSpec.issue_equivalent_flops_per_op. Semantic operation
counts are unchanged. Positive-operand lowering is an explicit approximation;
unproved operands and other architectures retain their existing cost policy.
"""

POLICY = 'h200_nonnegative_constant_integer_division/v1'
PACKED_MAX_POLICY = 'h200_unsigned_max_16x2_one_instruction/v1'


def issue_cost(primitive, arch):
    if (type(arch).__name__ in ('H200_SXM', 'H200_NVL') and
            primitive.instruction_form == 'unsigned_max_16x2' and
            primitive.engine == 'cuda' and primitive.op_class == 'max' and
            primitive.compute_dtype in ('int32', 'uint32') and
            primitive.input_dtype in ('int32', 'uint32') and
            primitive.result_dtype in ('int32', 'uint32')):
        # Source count remains scalar U16 lanes. On H200 VIMNMX.U16x2 issues
        # once for both lanes. This rule does not cover packed comparisons,
        # which may expand to several instructions, or float16 throughput.
        return .5, PACKED_MAX_POLICY
    divisor = primitive.constant_divisor
    if (type(arch).__name__ not in ('H200_SXM', 'H200_NVL') or
            primitive.engine != 'cuda' or primitive.compute_dtype not in ('int32', 'uint32') or
            primitive.op_class not in ('div', 'floordiv', 'mod') or
            not primitive.nonnegative_dividend or type(divisor) is not int or
            not 1 < divisor < (1 << 31)):
        return primitive.issue_units, None
    if divisor & (divisor - 1) == 0:
        return 2., POLICY
    # Reciprocal-division classes: some divisors require the correction/add
    # sequence. This is operand arithmetic, not a list of convolution divisors.
    shift = divisor.bit_length() - 1
    remainder = (1 << (32 + shift)) % divisor
    correction = divisor - remainder >= (1 << shift)
    units = (6. if correction else 4.) + (2. if primitive.op_class == 'mod' else 0.)
    return units, POLICY
