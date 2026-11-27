"""Architecture completion latency, separate from bandwidth service demand."""

TMA_POLICY = 'h200_tma_read_completion_extra_350ns/v1'
ASYNC_POLICY = 'h200_cp_async_read_completion_extra_235ns/v1'


def completion_extra(primitive, arch):
    # Independent cp.async + wait probes at 2--16 KiB measured approximately
    # 245--313 ns. Subtracting the H200 shared-port payload term (about
    # 10--80 ns) leaves approximately 235 ns. The compiler must prove this
    # read implementation; ordinary scalar LD/ST must not inherit it.
    if (type(arch).__name__ in ('H200_SXM', 'H200_NVL') and
            primitive.memory_completion_class == 'cp_async' and
            primitive.engine == 'ldst' and primitive.src_storage == 'global'):
        return 235e-9, ASYNC_POLICY
    # Independent H200 TMA + transaction-wait probes measure 446--515 ns
    # for 4--8 KiB, rising with payload. Keep the backend payload/service
    # term and model 350 ns of fixed issue/completion overhead. This is a
    # declared approximation, not a measured latency for the source kernel.
    if (type(arch).__name__ in ('H200_SXM', 'H200_NVL') and
            primitive.engine == 'tma' and primitive.src_storage == 'global' and
            primitive.dst_storage == 'smem'):
        return 350e-9, TMA_POLICY
    return None, None
