"""H200 integer cost classes, calibrated independently of kernel timings.

Units match ScalarWorkSpec.issue_equivalent_flops_per_op. Semantic operation
counts are unchanged. Positive-operand lowering is an explicit approximation;
unproved operands and other architectures retain their existing cost policy.
"""

POLICY = 'h200_nonnegative_constant_integer_division/v1'


def issue_cost(primitive, arch):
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
