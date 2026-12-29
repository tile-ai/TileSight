"""Example programs, one module per kernel, all written with ``KernelBuilder``.

Run any of them with ``python -m tilesight.tilesight_new_api.program.examples.<name>``; import the
builders with ``from tilesight.tilesight_new_api.program import examples as ex``.

Every example is a runnable fixture for the public contract: no hand-written
``Timing``; service, extra latency (default zero, from the latency table when
given), completion, II and boundaries are computed by ``analyze``.  Each
docstring names the TileLang reference file and variant the structure follows
(TileLang commit ``4c9cf5c7ea485e62312fb205c01cec68ad836075``; ``fa3_ws`` follows the
flash-attention ``hopper/`` kernel at ``2e53092`` and ``fa4_sm100`` its ``cute/flash_fwd_sm100.py`` at ``eaf806d``
instead); the
examples are modeling programs, not claims of equivalence with production
kernels, and accuracy is only what the validation entry has recorded.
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
    "flashmla_decode_program": "flashmla_decode",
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
