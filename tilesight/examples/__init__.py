"""Example programs, one module per kernel. README.md in this directory is the index.

Run one with ``python -m tilesight.examples.<module>``, or import the builders: ``from tilesight import examples``.

No program contains a time: ``analyze`` computes service, latency, II and boundaries. Each docstring names the kernel
source whose structure it follows and what it leaves out. TileLang sources are at commit
``4c9cf5c7ea485e62312fb205c01cec68ad836075``, flash-attention at ``2e53092`` (``fa3_ws``) and ``eaf806d`` (``fa4_sm100``).
"""

from importlib import import_module

_EXPORTS = {
    "TILELANG_COMMIT": "_common", "causal_kv_trips": "_common", "causal_valid_fraction": "_common",
    "causal_valid_fraction_rows": "_common", "report": "_common", "sectioned_lpt_order": "_common",
    "gemm_program": "gemm", "cutlass_sm90_unit_pipeline": "gemm", "gemm_splitk_program": "gemm_splitk",
    "gemm_sm100_program": "gemm_sm100", "sm100_accumulator_stages": "gemm_sm100", "elementwise_add_program": "elementwise_add",
    "reduce_sum_program": "reductions", "rms_norm_program": "reductions",
    "fa3_program": "fa3", "fa3_ws_program": "fa3_ws", "fa3_tile": "fa3_ws", "fa4_program": "fa4_ts", "fa4_wasp_program": "fa4_wasp",
    "fa4_ex2_emu_config": "fa4_wasp", "fa4_ex2_emu_fraction": "fa4_wasp", "fa4_sm100_program": "fa4_sm100",
    "flashmla_decode_program": "flashmla_decode", "flashmla_combine_program": "flashmla_decode",
    "gemm_batched_program": "gemm_batched", "gemm_persistent_program": "gemm_persistent",
    "gemm_int8_program": "gemm_quantized", "gemm_fp8_blockscaled_program": "gemm_quantized", "gemm_packed_weight_program": "gemm_quantized",
    "gemm_bias_relu_program": "gemm_fused_epilogue", "conv2d_im2col_program": "conv2d", "conv2d_depthwise_program": "conv2d",
    "elementwise_unary_program": "elementwise_ops", "add_bias_program": "elementwise_ops", "gemv_program": "gemv",
    "softmax_program": "normalization", "layer_norm_program": "normalization", "fa2_program": "fa2",
    "tk_ag_gemm": "distributed_gemm", "tk_gemm_rs": "distributed_gemm",
    "mamba2_chunk_state_program": "mamba2", "mamba2_chunk_scan_program": "mamba2",
}

__all__ = sorted(_EXPORTS)


def __getattr__(name):
    """Resolve ``examples.<builder>`` on first use (keeps ``python -m ...examples.<module>`` a clean run)."""

    module = _EXPORTS.get(name)
    if module is None:
        raise AttributeError("module %r has no attribute %r" % (__name__, name))
    value = getattr(import_module("." + module, __name__), name)
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(_EXPORTS))
