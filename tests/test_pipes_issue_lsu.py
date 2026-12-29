"""Execution pipes, the shared issue slot and the LSU port."""

import dataclasses

import pytest

from tilesight.arch.a100 import A100
from tilesight.arch.b200 import B200
from tilesight.arch.h100_sxm import H100_SXM
from tilesight.arch.h200_sxm import H200_SXM
from tilesight.arch.mi210 import MI210
from tilesight.core.periodic_schedule import (
    PeriodicDAG, Phase, ResourceUse, compute_lower_bounds,
)
from tilesight import program as sight
from tilesight.core.ir import ResourceTiming, Timing
from tilesight.core.ops.schema import GemmOpSpec
from tilesight.core.ops.throughput import ThroughputFallbackPolicy
from tilesight import examples as ex
from tilesight.program.contract import ContractError, ResourceOrder
from tilesight.program.generic_oracle import _warp_grid

OPTIONS = sight.Options(cache="fast")


def services(result, path):
    return dict(result.ops[path].cost_groups[0].service_s)


def lsu_rate(arch):
    """Bytes per second of the 128 B/clk port at the smem_bandwidth clock tag."""

    return 128.0 * (arch.sm_clock_tags_hz.get("smem_bandwidth") or arch.max_freq)


def test_wgmma_ss_reads_a_and_b_once_per_instruction_on_the_lsu_port():
    arch = H200_SXM().set_to_microbench()
    result = sight.analyze(ex.gemm_program(m=512, n=512, k=512, dtype="bf16"), arch, options=OPTIONS)
    mma = services(result, "main/k/mma")
    # 128 x 128 x 64 tile: A 2 B x 128 x 64 once (N <= 256), B 2 B x 64 x 128 for each of the two 64-row halves
    assert mma["lsu"] == pytest.approx(2.0 * (128 * 64 + 2 * 64 * 128) / lsu_rate(arch))
    assert mma["lsu"] < mma["tensor"]
    # 2 x 4 wgmma, each issued by the 4 warps of a warpgroup, at 4 x 0.95 warp instructions per clk
    assert mma["issue"] == pytest.approx(32.0 / (4 * 0.95 * arch.sm_clock_tags_hz["fp32_cuda_core_flops"]))
    load = services(result, "main/k/load_A")
    assert "lsu" not in load and "smem" in load      # a TMA fill: no LSU port, the exclusive smem port as before


def test_rs_gemm_reads_only_b_and_softmax_splits_into_pipes():
    arch = H200_SXM().set_to_microbench()
    program = ex.fa3_program(batch=1, heads=4, seq_len=1024, head_dim=64, block_m=128, block_n=128, stages=2)
    result = sight.analyze(program, arch, options=OPTIONS)
    pv = services(result, "main/kv/gemm_PV")
    assert pv["lsu"] == pytest.approx(2.0 * 2 * 128 * 64 / lsu_rate(arch))   # P in registers: only V (B) from SMEM
    softmax = services(result, "main/kv/online_softmax")
    assert "cuda" not in softmax and {"fma", "alu", "sfu", "issue"} <= set(softmax)
    f = arch.sm_clock_tags_hz["fp32_cuda_core_flops"]
    elements = 128 * 128
    assert softmax["alu"] == pytest.approx(1.5 * elements / (63.0 * f))      # max + convert (two per F2FP)
    assert softmax["fma"] == pytest.approx(2.0 * elements / (124.7 * f))     # sub + add
    assert softmax["issue"] == pytest.approx(4.5 * elements / 32 / (4 * 0.95 * f))


def test_architectures_without_measured_pipes_keep_the_blended_cuda_engine():
    arch = B200().set_to_microbench()
    program = ex.fa3_program(batch=1, heads=4, seq_len=1024, head_dim=64, block_m=128, block_n=128, stages=2)
    softmax = services(sight.analyze(program, arch, options=OPTIONS), "main/kv/online_softmax")
    assert "cuda" in softmax and "fma" not in softmax and "issue" in softmax


def test_load_method_sets_the_lsu_cost():
    arch = A100().set_to_microbench()                    # no TMA: GEMM tiles default to cp.async
    nbytes = 128 * 64 * 2
    for method, factor in ((None, 0.5), ("ldgsts", 0.5), ("ldg", 3.0)):
        kb = sight.KernelBuilder("main", grid={"n": 4, "m": 4}, threads=256)
        A = kb.tensor("A", (512, 512), "fp16")
        A_s = kb.shared("A_s", (128, 64), "fp16")
        acc = kb.fragment("acc", (128, 64), "fp16")
        with kb.loop("k", 8):
            kb.copy(A[sight.tiles("m"), sight.tiles("k")], A_s, name="load_A", method=method)
            kb.copy(A_s, acc, name="read_A")
        result = sight.analyze(kb.program(), arch, options=OPTIONS)
        load = services(result, "main/k/load_A")
        assert load["lsu"] == pytest.approx(factor * nbytes / lsu_rate(arch)), method
        assert services(result, "main/k/read_A")["lsu"] == pytest.approx(nbytes / lsu_rate(arch))   # LDS: 1x
    with pytest.raises(ContractError):
        kb.copy(A[sight.tiles("m"), sight.tiles("k")], A_s, name="bad", method="cp.async")


def _load_method(arch, **program):
    result = sight.analyze(ex.gemm_program(m=1024, n=1024, k=512, **program), arch, options=OPTIONS)
    return dict(result.ops["main/k/load_A"].cost_groups[0].provenance)["lsu_access"][0]


def test_the_default_load_method_follows_the_arch_default_protocol():
    """B6000 (default protocol cp.async) charges LDGSTS without a declaration."""

    from tilesight.arch.b6000 import B6000
    assert _load_method(B6000().set_to_microbench()) == "ldgsts"
    assert _load_method(B6000()) == "tma"                       # no latency_spec: the most advanced supported
    assert _load_method(B6000().set_to_microbench(), load_protocol="tma_mbarrier") == "tma"
    assert _load_method(H200_SXM().set_to_microbench()) == "tma"
    assert _load_method(A100().set_to_microbench()) == "ldgsts"
    assert _load_method(MI210().set_to_microbench(), block_k=32, stages=2) == "ldg"   # 64 KiB LDS


def _register_moves(arch):
    kb = sight.KernelBuilder("main", grid={"i": 4}, threads=128)
    X, Y = kb.tensor("X", (512, 64), "fp32"), kb.tensor("Y", (512, 64), "fp32")
    x = kb.fragment("x", (128, 64), "fp32")
    kb.copy(X[sight.tiles("i"), :], x, name="load_X")
    kb.copy(x, Y[sight.tiles("i"), :], name="store_Y")
    result = sight.analyze(kb.program(), arch, options=OPTIONS)
    return services(result, "main/load_X"), services(result, "main/store_Y"), 128 * 64 * 4


def test_ldg_to_registers_fills_l1_and_reads_it_on_the_lsu_pipe():
    """LDG to registers 2x lsu (fill + read); STG 1x lsu_global; CDNA 1x global."""

    arch = H200_SXM().set_to_microbench()
    load, store, nbytes = _register_moves(arch)
    assert load["lsu"] == pytest.approx(2.0 * nbytes / lsu_rate(arch)) and "lsu_global" not in load
    assert store["lsu_global"] == pytest.approx(nbytes / lsu_rate(arch)) and "lsu" not in store
    arch = MI210().set_to_microbench()
    load, _store, nbytes = _register_moves(arch)
    assert load["lsu_global"] == pytest.approx(nbytes / lsu_rate(arch)) and "lsu" not in load


def test_mfma_architecture_has_no_issue_port():
    arch = MI210().set_to_microbench()
    program = ex.gemm_program(m=512, n=512, k=512, block_k=32, stages=2, dtype="fp16", load_protocol="buffer_lds",
                              threads=256)
    result = sight.analyze(program, arch, options=OPTIONS)
    mma = services(result, "main/k/mma")
    assert "issue" not in mma and mma["lsu"] > 0.0
    load = services(result, "main/k/load_A")
    assert load["lsu"] == pytest.approx(load["lsu_global"])     # buffer_load into VGPRs, then ds_write


def test_shared_ports_keep_the_exclusive_smem_orderings():
    # the best / worst gap of this FA3 loop comes from orderings of the exclusive smem reservations; the shared
    # ports are only an extra bound and must not remove it
    arch = H200_SXM().set_to_microbench()
    program = ex.fa3_program(batch=1, heads=4, seq_len=768, head_dim=64, block_m=192, block_n=192, pv_via_smem=True)
    ii = sight.analyze(program, arch, options=sight.Options(cache="fast", ii_mode="periodic_best")).regions["main/kv"]
    assert ii.groups[0].ii.worst_ii_s > ii.groups[0].ii.best_ii_s * 1.1


def test_shared_ports_bound_the_ii_without_a_reservation():
    phases = (Phase("a", latency=1.0, resources=(ResourceUse("tensor", service_time=1.0),)),
              Phase("b", latency=1.0, resources=(ResourceUse("fma", service_time=1.0),)))
    plain = PeriodicDAG(phases=phases)
    shared = PeriodicDAG(phases=phases, shared_service=(("lsu", 1.5),))
    assert compute_lower_bounds(plain).resource_ii == pytest.approx(1.0)
    assert compute_lower_bounds(shared).resource_ii == pytest.approx(1.5)


def test_warp_grid_minimises_operand_traffic():
    assert _warp_grid(128, 128, 4, 16, 8) == (2, 2)
    assert _warp_grid(128, 256, 8, 16, 8) == (2, 4)
    assert _warp_grid(256, 128, 8, 16, 8) == (4, 2)


def traffic(result, path):
    return result.ops[path].cost_groups[0].traffic_per_execution


def test_compute_ops_count_register_smem_and_tmem_operand_traffic():
    arch = H200_SXM().set_to_microbench()
    program = ex.fa3_program(batch=1, heads=4, seq_len=1024, head_dim=64, block_m=128, block_n=128, stages=2)
    result = sight.analyze(program, arch, options=OPTIONS)
    elements = 128 * 128
    softmax = traffic(result, "main/kv/online_softmax")    # max, sub, add: 2 in 1 out; exp2: 1 / 1; convert: 1 / 0.5
    assert softmax.register_read_bytes == pytest.approx(4 * 8.0 * elements)
    assert softmax.register_write_bytes == pytest.approx(4 * 4.5 * elements)
    qk = traffic(result, "main/kv/gemm_QK")               # SS: SMEM operands; fp32 accumulator read and written per MMA
    acc = 4 * 128 * 128 * (64 // 16)
    assert qk.smem_read_bytes == pytest.approx(2.0 * (128 * 64 + 2 * 64 * 128))
    assert qk.register_read_bytes == pytest.approx(acc) and qk.register_write_bytes == pytest.approx(acc)
    pv = traffic(result, "main/kv/gemm_PV")               # RS: P (A) read from registers too
    assert pv.register_read_bytes == pytest.approx(4 * 128 * 64 * (128 // 16) + 2 * 128 * 128)
    assert result.launches["main"].traffic_total.value("register_read_bytes") is not None


def test_tcgen05_accumulates_in_tmem_and_unknown_paths_stay_unknown():
    from tilesight.arch.h100_sxm import H100_SXM

    program = ex.gemm_program(m=512, n=512, k=512, dtype="fp16")
    mma = traffic(sight.analyze(program, B200().set_to_microbench(), options=OPTIONS), "main/k/mma")
    assert mma.register_read_bytes == 0.0 and mma.tmem_write_bytes == pytest.approx(4 * 128 * 128 * (64 // 16))
    unknown = sight.analyze(program, H100_SXM(), options=OPTIONS).ops["main/k/mma"]   # no MMA path declared
    assert unknown.cost_groups[0].traffic_source == "compute_internal_unknown"


def test_fa3_ws_splits_the_mma_warpgroups_and_keeps_an_ordering_envelope():
    arch = H200_SXM().set_to_microbench()
    for head_dim, wgs, rs in ((64, 3, False), (128, 2, True)):
        program = ex.fa3_ws_program(batch=1, heads=4, seq_len=1024, head_dim=head_dim)
        meta = dict(program.launches[0].metadata)
        assert meta["mma_warpgroups"] == wgs and meta["mma_pv_rs"] is rs
        ii = sight.analyze(program, arch, options=sight.Options(cache="fast", ii_mode="periodic_best")).regions["main/kv"]
        assert ii.groups[0].ii.worst_ii_s > ii.groups[0].ii.best_ii_s     # the warpgroups' orderings differ
    assert ex.fa3_tile(64) == (192, 192, False) and ex.fa3_tile(128) == (128, 176, True)


def _fma_program(dtype):
    kb = sight.KernelBuilder("main", grid={"m": 4}, threads=256)
    X, Y = kb.tensor("X", (256, 1024), dtype), kb.tensor("Y", (256, 1024), dtype)
    x, y = kb.fragment("x", (64, 1024), dtype), kb.fragment("y", (64, 1024), dtype)
    kb.copy(X[sight.tiles("m"), :], x, name="load", actor="threads")
    kb.elementwise("op", [x, x], y, (("fma", 1.0, "cuda"),), compute_dtype=dtype, actor="threads")
    kb.copy(y, Y[sight.tiles("m"), :], name="store", actor="threads")
    return kb.program(name="fma_" + dtype)


def test_only_fp32_and_fp16_cuda_work_runs_on_the_measured_pipes():
    arch = H200_SXM().set_to_microbench()
    instructions = 64 * 1024       # one FMA per element
    assert services(sight.analyze(_fma_program("fp32"), arch, options=OPTIONS), "main/op")["fma"] == pytest.approx(
        instructions / (124.7 * arch.sm_clock_tags_hz["fp32_cuda_core_flops"]))
    for dtype, param in (("fp64", "fp64_cuda_core_flops"), ("int32", "int32_cuda_core_flops")):
        op = services(sight.analyze(_fma_program(dtype), arch, options=OPTIONS), "main/op")
        assert "fma" not in op and op["cuda"] == pytest.approx(instructions / (getattr(arch, param) / arch.sm_count / 2))
    explicit = sight.Options(cache="fast", throughput_fallback=ThroughputFallbackPolicy(
        explicit_capacities=(("cuda.fp32.fma", 1.0e12),)))
    op = services(sight.analyze(_fma_program("fp32"), arch, options=explicit), "main/op")
    assert "fma" not in op and op["cuda"] == pytest.approx(instructions / (1.0e12 / arch.sm_count / 2))


def _with_cuda_order(program, actor):
    launch = program.launches[0]
    loop = launch.body
    body = loop.body
    if actor:
        body = dataclasses.replace(body, actors=tuple(dataclasses.replace(a, resource="cuda") if a.name == "wg" else a
                                                      for a in body.actors))
    else:
        body = dataclasses.replace(body, resource_orders=(ResourceOrder("cuda", (("mul", 0), ("mx", 0))),))
    launch = dataclasses.replace(launch, body=dataclasses.replace(loop, body=body))
    return dataclasses.replace(program, launches=(launch,))


def test_a_fixed_cuda_order_orders_each_cuda_pipe():
    kb = sight.KernelBuilder("main", grid={"m": 132}, threads=256)
    X = kb.tensor("X", (132 * 64, 1024), "fp32")
    x_s = kb.shared("x_s", (64, 256), "fp32", stages=2)
    a, b = kb.fragment("a", (64, 256), "fp32"), kb.fragment("b", (64, 256), "fp32")
    with kb.loop("k", 4, stages=2):
        kb.copy(X[sight.tiles("m"), sight.tiles("k")], x_s, name="load")
        kb.elementwise("mul", [x_s, x_s], a, (("mul", 1.0, "cuda"),), actor="wg")      # FMA pipe
        kb.elementwise("mx", [a, a], b, (("max", 1.0, "cuda"),), actor="wg")           # ALU pipe
    program = kb.program(name="cuda_order")
    arch = H200_SXM().set_to_microbench()
    plain = sight.analyze(program, arch, options=OPTIONS).launches["main"].kernel_body_s
    for actor in (True, False):
        ordered = sight.analyze(_with_cuda_order(program, actor), arch, options=OPTIONS)
        assert ordered.launches["main"].kernel_body_s == pytest.approx(plain)


def test_finite_witness_respects_the_shared_ports():
    load = sight.Load("ld", "global", "smem", "tma", bytes=1024, actor="p", writes=("buf",),
                   timing=Timing(4e-9, (ResourceTiming("tma", 4e-9),)))
    tensor = sight.Compute("c1", GemmOpSpec(m=8, n=8, k=8, compute_dtype="fp16"), actor="t", reads=("buf",),
                        timing=Timing(4e-9, (ResourceTiming("tensor", 4e-9), ResourceTiming("lsu", 4e-9))))
    fma = sight.Compute("c2", GemmOpSpec(m=8, n=8, k=8, compute_dtype="fp16"), actor="u", reads=("buf",),
                     timing=Timing(4e-9, (ResourceTiming("fma", 4e-9), ResourceTiming("lsu", 4e-9))))
    pipeline = sight.Pipeline(actors=(sight.Actor("p", (load,)), sight.Actor("t", (tensor,)), sight.Actor("u", (fma,))),
                           buffers=(sight.Buffer("buf", "smem", (8,), "fp16", slots=4),),
                           buffer_slots=(sight.BufferSlots("buf", sight.start(load), sight.done(fma), 4),))
    program = sight.Program((sight.Launch("main", sight.Loop("k", 8, body=pipeline, boundary_anchor_op="c1"),
                                    (sight.WorkAxis("i", 1),)),))
    totals = {}
    for policy in ("periodic_witness", "finite_witness"):
        result = sight.analyze(program, H100_SXM(), options=sight.Options(
            cache="none", ii_mode="periodic_best", boundary_policy=policy, missing_traffic_policy="assume_miss"))
        group = result.regions["main/k"].groups[0]
        assert group.ii.selected_ii_s == pytest.approx(8e-9)            # the LSU (2 x 4 ns), not the exclusive 4 ns
        totals[policy] = group.total_s
    # 8 iterations of 8 ns of LSU work cannot finish in less than 64 ns
    assert totals["finite_witness"] == pytest.approx(64e-9) == pytest.approx(totals["periodic_witness"])


def test_buffers_declared_on_the_pipeline_set_the_mma_operand_path():
    arch = H200_SXM().set_to_microbench()
    program = ex.fa3_program(batch=1, heads=4, seq_len=1024, head_dim=64)
    launch = program.launches[0]
    loop = launch.body
    moved = dataclasses.replace(launch, buffers=(), body=dataclasses.replace(
        loop, body=dataclasses.replace(loop.body, buffers=tuple(launch.buffers))))
    for prog in (program, dataclasses.replace(program, launches=(moved,))):
        pv = services(sight.analyze(prog, arch, options=OPTIONS), "main/kv/gemm_PV")
        assert pv["lsu"] == pytest.approx(2.0 * 2 * 128 * 64 / lsu_rate(arch))   # P in registers: only V from SMEM
