"""Every example program is built and analysed on each GPU it claims, and its work and traffic equal closed-form values.

These checks say that the programs are well formed and conserve operations and bytes. They say nothing about accuracy.
"""
from fnmatch import fnmatch

import pytest

import tilesight as sight
from tilesight import examples as ex
from tilesight.arch.a100 import A100
from tilesight.arch.b200 import B200
from tilesight.arch.b6000 import B6000
from tilesight.arch.h200_sxm import H200_SXM
from tilesight.arch.mi210 import MI210
from tilesight.distributed import B200_NVLINK, H200_NVLINK, Node, Ulysses

ARCH = {"A100": A100, "H200": H200_SXM, "B200": B200, "B6000": B6000, "MI210": MI210}
ALL = ("A100", "H200", "B200", "B6000", "MI210")
NV = ("A100", "H200", "B200", "B6000")

# unmasked scores of one causal head, seq 256
TRI = 256 * 257 // 2

# name: (program, GPUs, {op: loaded or stored bytes}, {op: useful FLOPs})
CASES = {
    "gemm": (lambda: ex.gemm_program(m=512, n=256, k=128, dtype="fp16", stages=2), ALL,
             {"main/k/load_A": 2 * 512 * 128 * 2, "main/k/load_B": 4 * 256 * 128 * 2, "main/k/store_C": 512 * 256 * 2},
             {"main/k/mma": 2 * 512 * 256 * 128}),
    "gemm_input_stationary": (lambda: ex.gemm_program(m=512, n=256, k=64, block_k=64, stages=1), ALL,
                              {"main/k/load_A": 2 * 512 * 64 * 2}, {"main/k/mma": 2 * 512 * 256 * 64}),
    "gemm_sm100": (lambda: ex.gemm_sm100_program(m=512, n=256, k=128, mma_m=256, cta_group=2), ("B200",),
                   {"main/k/load_A": 2 * 512 * 128 * 2, "main/k/load_B": 2 * 256 * 128 * 2, "main/k/store_C": 512 * 256 * 2},
                   {"main/k/mma": 2 * 512 * 256 * 128}),
    "gemm_splitk": (lambda: ex.gemm_splitk_program(m=256, n=256, k=512, splits=2, stages=2), ALL,
                    {"main/k/store_partial": 2 * 256 * 256 * 4, "reduce/split/load_partial": 2 * 256 * 256 * 4,
                     "reduce/split/store_C": 256 * 256 * 2},
                    {"main/k/mma": 2 * 256 * 256 * 512, "reduce/split/accumulate": 2 * 256 * 256}),
    "gemm_persistent": (lambda: ex.gemm_persistent_program(m=512, n=512, k=128, sms=8), ("H200", "B200"),
                        {"main/k/load_A": 2 * 512 * 128 * 2, "main/k/load_B": 4 * 512 * 128 * 2, "main/k/store_C": 512 * 512 * 2},
                        {"main/k/mma": 2 * 512 * 512 * 128}),
    "gemm_batched": (lambda: ex.gemm_batched_program(batch=3, m=256, n=256, k=128), ALL,
                     {"main/k/load_A": 3 * 2 * 256 * 128 * 2, "main/k/load_B": 3 * 2 * 256 * 128 * 2, "main/k/store_C": 3 * 256 * 256 * 2},
                     {"main/k/mma": 3 * 2 * 256 * 256 * 128}),
    "gemm_batched_shared_b": (lambda: ex.gemm_batched_program(batch=3, m=256, n=256, k=128, shared_b=True), ALL,
                              {"main/k/load_B": 3 * 2 * 256 * 128 * 2}, {"main/k/mma": 3 * 2 * 256 * 256 * 128}),
    "gemm_int8": (lambda: ex.gemm_int8_program(m=256, n=256, k=128), ("A100", "H200", "B6000", "MI210"),
                  {"main/k/load_A": 2 * 256 * 128, "main/k/store_C": 256 * 256 * 4}, {"main/k/mma": 2 * 256 * 256 * 128}),
    "gemm_fp8_blockscaled": (lambda: ex.gemm_fp8_blockscaled_program(m=256, n=256, k=256), ("H200", "B200"),
                             {"main/k/load_A": 2 * 256 * 256, "main/k/load_B": 4 * 256 * 256, "main/k/load_scale_a": 2 * 256 * 2 * 4,
                              "main/k/load_scale_b": 4 * 2 * 2 * 4, "main/k/store_C": 256 * 256 * 2},
                             {"main/k/mma": 2 * 256 ** 3, "main/k/accumulate": 2 * 256 * 256 * 2}),
    "gemm_int8xint2": (lambda: ex.gemm_packed_weight_program(m=128, n=128, k=128, bits=2), ("H200", "B6000"),
                       {"main/k/load_A": 2 * 128 * 128, "main/k/load_B": 2 * 128 * 128 // 4, "main/k/store_C": 128 * 128 * 4},
                       {"main/k/mma": 2 * 128 ** 3, "main/k/unpack": 0.5 * 2 * 128 * 128}),
    "gemm_int8xint4": (lambda: ex.gemm_packed_weight_program(m=128, n=128, k=128, bits=4), ("H200", "B6000"),
                       {"main/k/load_B": 2 * 128 * 128 // 2}, {"main/k/mma": 2 * 128 ** 3}),
    "gemm_bias_relu": (lambda: ex.gemm_bias_relu_program(m=256, n=256, k=128, stages=2), ALL,
                       {"main/k/load_bias": 2 * 256 * 4, "main/k/store_C": 256 * 256 * 2},
                       {"main/k/mma": 2 * 256 * 256 * 128, "main/k/add_bias": 256 * 256, "main/k/relu": 256 * 256}),
    "gemm_then_bias_relu": (lambda: ex.gemm_bias_relu_program(m=256, n=256, k=128, stages=2, fused=False), ALL,
                            {"main/k/store_C": 256 * 256 * 2, "bias_relu/load_C": 256 * 256 * 2, "bias_relu/store_D": 256 * 256 * 2},
                            {"bias_relu/add_bias": 256 * 256}),
    "conv2d_im2col": (lambda: ex.conv2d_im2col_program(batch=2, height=16, width=16, channels=64, filters=128), ALL,
                      {"main/position/c/im2col": 9 * 512 * 64 * 2, "main/position/c/load_kernel": 8 * 9 * 64 * 128 * 2,
                       "main/position/store_out": 512 * 128 * 2},
                      {"main/position/c/mma": 2 * 512 * 128 * 9 * 64}),
    "conv2d_depthwise": (lambda: ex.conv2d_depthwise_program(batch=2, height=16, width=16, channels=64), ALL,
                         {"main/load_data": 2 * 4 * 10 * 10 * 64 * 2, "main/load_kernel": 8 * 9 * 64 * 2, "main/store_out": 2 * 16 * 16 * 64 * 2},
                         {"main/window": 2 * 9 * 2 * 16 * 16 * 64}),
    "elementwise_add": (lambda: ex.elementwise_add_program(m=128, n=300), ALL,
                        {"main/load_A": 128 * 300 * 2, "main/store_C": 128 * 300 * 2}, {"main/add": 4 * 128 * 300}),
    "relu": (lambda: ex.elementwise_unary_program(m=128, n=512, function="relu"), ALL,
             {"main/load_X": 128 * 512 * 2, "main/store_Y": 128 * 512 * 2}, {"main/relu": 128 * 512}),
    "gelu": (lambda: ex.elementwise_unary_program(m=128, n=512, function="gelu"), ALL, {}, {"main/gelu": 10 * 128 * 512}),
    "add_bias": (lambda: ex.add_bias_program(m=128, n=512), ALL,
                 {"main/load_X": 128 * 512 * 4, "main/load_bias": 2 * 512 * 4}, {"main/add": 128 * 512}),
    "reduce_sum": (lambda: ex.reduce_sum_program(rows=64, hidden=1024), ALL,
                   {"main/k/load_X": 64 * 1024 * 2, "main/k/store_sum": 64 * 4}, {"main/k/reduce": 64 * 1024}),
    "rms_norm": (lambda: ex.rms_norm_program(rows=64, hidden=1024, block_k=128), ALL,
                 {"main/k/load_X_pass1": 64 * 1024 * 2, "main/k2/load_X_pass2": 64 * 1024 * 2, "main/k2/store_Y": 64 * 1024 * 2},
                 {"main/k/sum_squares": 2 * 64 * 1024, "main/k2/normalize": 64 * 1024}),
    "gemv": (lambda: ex.gemv_program(n=64, k=1024), ALL,
             {"main/k/load_B": 64 * 1024 * 2, "main/k/load_x": 4 * 1024 * 2, "main/k/store_y": 64 * 2},
             {"main/k/accumulate": (2 + 2) * 64 * 1024, "main/k/reduce_threads": 64 * 16}),
    "softmax": (lambda: ex.softmax_program(rows=16, cols=16384), ALL,
                {"main/n/load_X_pass1": 16 * 16384 * 2, "main/n2/load_X_pass2": 16 * 16384 * 2, "main/n2/store_Y": 16 * 16384 * 2},
                {"main/n/max": 16 * 16384, "main/n/sum": 16 * 16384, "main/n2/normalize": 4 * 16 * 16384}),
    "layer_norm": (lambda: ex.layer_norm_program(rows=16, hidden=1024), ALL,
                   {"main/load_X": 16 * 1024 * 2, "main/load_gamma": 16 * 1024 * 2, "main/store_Y": 16 * 1024 * 2, "main/store_mean": 16 * 4},
                   {"main/sum": 16 * 1024, "main/sum_squares": 2 * 16 * 1024, "main/normalize": 6 * 16 * 1024}),
    "fa2": (lambda: ex.fa2_program(heads=2, seq_len=256, head_dim=64), ALL,
            {"main/kv/load_K": 2 * 4 * 256 * 64 * 2, "main/kv/load_Q": 2 * 256 * 64 * 2, "main/kv/store_O": 2 * 256 * 64 * 2},
            {"main/kv/gemm_QK": 2 * 2 * 256 * 256 * 64, "main/kv/gemm_PV": 2 * 2 * 256 * 256 * 64}),
    "fa2_causal_gqa": (lambda: ex.fa2_program(heads=4, kv_heads=2, seq_len=256, head_dim=64, causal=True, stages=2), ALL,
                       {"main/kv/load_K": 4 * (1 + 2 + 3 + 4) * 64 * 64 * 2}, {"main/kv/gemm_QK": 2 * 4 * TRI * 64}),
    "fa3": (lambda: ex.fa3_program(heads=2, seq_len=256, head_dim=64, causal=True), ("H200",),
            {"main/kv/load_K": 2 * 3 * 128 * 64 * 2, "main/kv/store_O": 2 * 256 * 64 * 2},
            {"main/kv/gemm_QK": 2 * 2 * TRI * 64, "main/kv/gemm_PV": 2 * 2 * TRI * 64}),
    "fa3_ws": (lambda: ex.fa3_ws_program(heads=2, seq_len=256, head_dim=128), ("H200",),
               {"main/kv/load_K": 2 * 2 * 256 * 128 * 2, "main/kv/store_O*": 2 * 256 * 128 * 2},
               {"main/kv/gemm_QK*": 2 * 2 * 256 * 256 * 128, "main/kv/gemm_PV*": 2 * 2 * 256 * 256 * 128}),
    "fa4_ts": (lambda: ex.fa4_program(heads=2, seq_len=256, head_dim=64, causal=True), ("B200",),
               {"main/kv/load_K": 2 * 3 * 128 * 64 * 2}, {"main/kv/gemm_QK": 2 * 2 * TRI * 64}),
    "fa4_wasp": (lambda: ex.fa4_wasp_program(heads=2, seq_len=256, head_dim=64), ("B200",),
                 {"main/kv/load_K": 2 * 2 * 256 * 64 * 2, "main/kv/store_O": 2 * 256 * 64 * 2}, {"main/kv/gemm_QK": 2 * 2 * 256 * 256 * 64}),
    "fa4_sm100": (lambda: ex.fa4_sm100_program(heads=2, seq_len=512, head_dim=128), ("B200",),
                  {"main/kv/store_O*": 2 * 512 * 128 * 2},
                  {"main/kv/gemm_QK*": 2 * 2 * (512 * 513 // 2) * 128, "main/kv/gemm_PV*": 2 * 2 * (512 * 513 // 2) * 128}),
    "flashmla_decode": (lambda: ex.flashmla_decode_program(batch=1, kv_len=512, num_splits=1), ("H200",),
                        {"main/kv/load_KV": 2 * 512 * 512 * 2, "main/kv/store_O": 128 * 512 * 2},
                        {"main/kv/gemm_QK": 2 * 128 * 512 * 512, "main/kv/gemm_QK_pe": 2 * 128 * 512 * 64}),
    "flashmla_decode_split": (lambda: ex.flashmla_decode_program(batch=1, kv_len=512, num_splits=2), ("H200",),
                              {"main/kv/store_O": 2 * 128 * 512 * 4, "combine/split/store_O": 128 * 512 * 2},
                              {"main/kv/gemm_PV": 2 * 128 * 512 * 512}),
    "flashmla_combine_sm90": (lambda: ex.flashmla_combine_program(batch=2, num_splits=4, target="sm_90a"), ("H200",),
                              {"combine/split/load_partial": 2 * 128 * 4 * 512 * 2, "combine/split/store_O": 2 * 128 * 512 * 2}, {}),
    "flashmla_combine_sm120": (lambda: ex.flashmla_combine_program(batch=2, num_splits=4, target="sm_120a"), ("B6000",),
                               {"combine/split/load_partial": 2 * 128 * 4 * 512 * 2, "combine/split/store_O": 2 * 128 * 512 * 2}, {}),
    "mamba2_chunk_state": (lambda: ex.mamba2_chunk_state_program(batch=1, chunks=2, heads=2, chunk_size=128), ALL,
                           {"main/k/load_x": 2 * (2 * 2 * 128 * 64) * 2, "main/k/load_B": 2 * (2 * 128 * 128) * 2,
                            "main/k/store_out": 2 * 2 * 64 * 128 * 2},
                           {"main/k/mma": 2 * (2 * 2) * 64 * 128 * 128}),
    "mamba2_chunk_scan": (lambda: ex.mamba2_chunk_scan_program(batch=1, chunks=2, heads=2, chunk_size=128), NV,
                          {"main/k/load_cb": 4 * 3 * 64 * 64 * 2, "main/k/load_x": 4 * 3 * 64 * 64 * 2, "main/k/store_out": 4 * 128 * 64 * 2},
                          {"main/k/mma": 2 * 4 * (128 * 129 // 2) * 64, "main/k/mma_prev": 2 * 4 * 128 * 64 * 128}),
}


@pytest.mark.parametrize("name,gpu", [(name, gpu) for name, case in CASES.items() for gpu in case[1]])
def test_example(name, gpu):
    build, _gpus, moved, flops = CASES[name]
    result = sight.analyze(build(), ARCH[gpu]().set_to_microbench(), options=sight.Options(cache="fast"))
    assert result.program.total_s > 0 and not result.diagnostics.unsupported
    for field, table in (("useful_bytes", moved), ("useful_flops", flops)):
        for pattern, expected in table.items():      # "gemm_QK*" sums the warpgroups or Q stages of one kernel
            ops = [op for path, op in result.ops.items() if fnmatch(path, pattern)]
            assert sum(getattr(op, field) for op in ops) == pytest.approx(expected, rel=1e-9), pattern
    for op in result.ops.values():                   # what the caches are asked for is what the program moves
        traffic = op.traffic_total
        if op.kind == "load" and "l2_read_request_bytes" not in traffic.unknown_fields and traffic.payload_read_bytes:
            assert traffic.payload_read_bytes == pytest.approx(op.useful_bytes, rel=1e-9), op.path


def test_every_builder_has_a_case():
    source = open(__file__).read()
    missing = [name for name in ex.__all__ if name.endswith("_program") and "ex.%s(" % name not in source]
    assert not missing


@pytest.mark.parametrize("gpu", ["h200", "b200"])
def test_distributed_gemm(gpu):
    node = Node(gpu, ranks=8)
    m, k, n = 8192, 2048, 2048
    program, comm, kwargs = ex.tk_ag_gemm(node, m, k, n, comm_sms=8)
    result = node.predict(program, comm, **kwargs)
    assert result.total_s >= result.compute_s > 0
    [link] = result.transfers
    assert (link.primitive, link.size, link.payload.tx) == ("multicast", 2 * m * k, 2 * m * k // 8)      # each rank sends its rows of A
    program, comm, kwargs = ex.tk_gemm_rs(node, m, k, n)
    result = node.predict(program, comm, **kwargs)
    [link] = result.transfers
    assert (link.primitive, link.size, link.payload.tx) == ("add", 2 * m * n, 2 * m * n * 7 // 8)       # and 7/8 of its partial C


@pytest.mark.parametrize("link", [H200_NVLINK, B200_NVLINK], ids=["h200", "b200"])
def test_ulysses(link):
    case = Ulysses(batch=1, seq_len=2048, heads=128)
    p = case.predict(link)
    assert case.rank_bytes == p.exchange.size == 2048 * 16 * 128 * 2                 # one of Q, K, V, O of 16 heads
    assert p.total_s == pytest.approx(p.attention.kernel_body_s + p.launch_s + 4 * p.exchange_s)


def test_collectives_run(capsys):
    from tilesight.examples import collectives

    collectives.main()
    assert capsys.readouterr().out.count("all_to_all") == 2
