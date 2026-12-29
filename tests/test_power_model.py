"""tilesight.power: activity extraction, the power model and the power-capped clock."""
from dataclasses import replace

import pytest

import tilesight as sight
from tilesight.arch.h200_sxm import H200_SXM
from tilesight.power import Activity, PowerModel, activity_from_result, predict
from tilesight import examples as ex

ARCH = H200_SXM().set_to_microbench()
OPTS = sight.Options(cache="fast", ii_mode="resource_ii")


@pytest.fixture(scope="module")
def model():
    return PowerModel.load("h200_sxm")


def _gemm(m=4096, n=4096, k=4096):
    return ex.gemm_program(m=m, n=n, k=k, block_m=128, block_n=256, block_k=64, stages=4, dtype="bf16")


def _activity(program, clock=1.5e9, data="gaussian"):
    r = sight.analyze(program, ARCH, options=OPTS, context=sight.Context(clock_overrides=(("sm", clock),)))
    return r, activity_from_result(r, program, data=data)


def test_activity_matches_traffic_totals():
    prog = _gemm()
    r, a = _activity(prog)
    t = r.launches["main"].traffic_total
    l15 = a.count("tma_l15_byte") + a.count("tma_l2_byte") + a.count("tma_dram_byte")
    assert l15 == pytest.approx(t.l1_5_read_request_bytes, rel=1e-9)
    assert a.count("tma_l2_byte") + a.count("tma_dram_byte") == pytest.approx(t.l2_read_request_bytes, rel=1e-9)
    assert a.count("mem_read_byte") == pytest.approx(t.ddr_read_bytes, rel=1e-9)
    assert a.count("tensor_bf16_flop") == pytest.approx(2.0 * 4096 ** 3, rel=1e-9)
    assert a.count("mma_operand_byte") == pytest.approx(t.smem_read_bytes, rel=1e-9)
    assert a.gap_s == pytest.approx(r.launches["main"].launch_overhead_s + r.launches["main"].host_dispatch_s)


def test_power_increases_with_clock(model):
    _r, a = _activity(_gemm())
    powers = [model.power(a, f * 1e9).total_w for f in (0.9, 1.2, 1.5, 1.8, 1.98)]
    assert all(p1 < p2 for p1, p2 in zip(powers, powers[1:]))
    p = model.power(a, 1.98e9)
    assert p.f_eff_hz < p.f_target_hz          # tensor work runs below the target clock
    assert p.total_w == pytest.approx(p.die_total_w + p.mem_total_w)


def test_solve_light_and_heavy(model):
    _r, a = _activity(_gemm())
    light = replace(a, duration_s=a.duration_s * 50)       # same work spread over 50x the time
    assert model.solve(lambda f: light).limited_by == "f_max"
    heavy = model.solve(lambda f: replace(a, duration_s=a.duration_s * a.sm_clock_hz / f, sm_clock_hz=f))
    assert heavy.limited_by in ("board", "die_estimate")
    assert heavy.power.total_w <= model.p_set_w + 1.0
    assert model.f_min_hz < heavy.f_target_hz < model.f_max_hz


def test_low_entropy_data_runs_faster_but_is_capped_below_the_board(model):
    _r, a = _activity(_gemm())
    at = lambda data: (lambda f: replace(a, duration_s=a.duration_s * a.sm_clock_hz / f, sm_clock_hz=f, data=data))
    g = model.solve(at("gaussian"))
    z = model.solve(at("zero"))
    assert z.f_eff_hz > g.f_eff_hz
    if z.limited_by == "die_estimate":
        assert z.power.total_w < model.p_set_w - 50.0


def test_predict_gemm():
    pred = predict(_gemm(2048, 2048, 2048), ARCH, options=OPTS)
    s = pred.solution
    assert pred.power_w == s.power.total_w > 0
    assert pred.to_dict()["power_w"] == pred.power_w
    assert 0.6e9 <= s.f_eff_hz <= 1.98e9
    assert pred.kernel_body_s >= pred.f_max_duration_s * 0.999
    assert pred.result.launches["main"].kernel_body_s == pytest.approx(pred.kernel_body_s)
    grid = [t for _f, t in pred.grid]
    assert all(t1 >= t2 for t1, t2 in zip(grid, grid[1:]))     # slower clock, longer kernel


# ---------------------------------------------------------------------------- B6000 (event set "b6000")
from tilesight.arch.b6000 import B6000  # noqa: E402
from tilesight.power import board_model  # noqa: E402

B6000_ARCH = B6000().set_to_microbench()
B6000_OPTS = sight.Options(cache="fast", cache_sample_budget=256, ii_mode="resource_ii")


@pytest.fixture(scope="module")
def b6000():
    return PowerModel.load("b6000")


def _b6000_gemm(m=4096, n=4096, k=4096):
    return ex.gemm_program(m=m, n=n, k=k, block_m=256, block_n=128, block_k=32, stages=3, dtype="fp16",
                           accumulation_dtype="fp16", threads=256)


def test_b6000_calibration_terms(b6000):
    assert b6000.event_set == "b6000" and dict(b6000.activity_options) == {"smem_fill": "l2"}
    assert b6000.die_limit_w is None and b6000.rho(2.0e9) == 1.0          # no limiter B, no tensor clock stretch
    assert b6000.ceiling_hz(35.0) == b6000.f_max_rel_hz < b6000.ceiling_hz(55.0) == b6000.f_max_hz
    assert b6000.data_factor("gauss", "tensor_flop") == b6000.data_factor("gaussian", "tensor_flop") == 1.0
    assert b6000.data_factor("sparse:0.5", "tensor_flop") == b6000.data_factor("sparse50", "tensor_flop") < 1.0
    assert PowerModel.from_dict(b6000.to_dict()) == b6000


def test_b6000_board_model_form():
    """board_model is the B6000 fit's formula: P = P_const + (P_leak + k_T dT) v + v^2 f (c_chip + c_sm n)
    + v^2 sum e_u r_u + sum e_m r_m, v = 1 - s (f_ref - f) / f_ref + dv_rel rel."""
    m = board_model("toy_gpu0", p_cap_w=600.0, eta=1.0, f_ref_hz=2.4e9, f_ceiling_hz=2.4e9, p_const_w=20.0,
                    p_leak_w=30.0, k_temp_w_per_c=2.0, t_ref_c=50.0, c_chip=1e-8, c_sm=5e-11,
                    e_core={"tensor_flop": 1e-12}, e_mem={"dram_rd_byte": 1e-10}, vf_slope=0.5, rel_offset=0.1,
                    t_rel_c=40.0, f_ceiling_rel_hz=2.3e9)
    a = Activity(duration_s=1.0, sm_clock_hz=2.0e9, active_sms=100, events=(("dram_rd_byte", 1e12),
                                                                             ("tensor_flop", 2e14)))
    for t, rel in ((60.0, 0.0), (35.0, 1.0)):
        v = 1.0 - 0.5 * (2.4e9 - 2.0e9) / 2.4e9 + 0.1 * rel
        want = 20.0 + (30.0 + 2.0 * (t - 50.0)) * v + v * v * 2.0e9 * (1e-8 + 5e-11 * 100) + v * v * 200.0 + 100.0
        assert m.power(a, 2.0e9, temp_c=t).total_w == pytest.approx(want, rel=1e-12)


def test_b6000_predict_gemm(b6000):
    prog = _b6000_gemm()
    g = predict(prog, B6000_ARCH, options=B6000_OPTS, data="gaussian", temp_c=55.0, tensor_accum="fp16")
    z = predict(prog, B6000_ARCH, options=B6000_OPTS, data="zero", temp_c=55.0, tensor_accum="fp16")
    assert g.solution.limited_by == "board" and g.solution.power.total_w <= b6000.p_set_w + 1e-6
    assert z.solution.limited_by == "f_max" and z.f_eff_hz == b6000.f_max_hz        # zeros never reach 600 W
    e = predict(prog, B6000_ARCH, options=B6000_OPTS, data="gaussian", temp_c=55.0, tensor_accum="fp16", exact=True)
    assert e.f_eff_hz == pytest.approx(g.f_eff_hz, abs=2e6)
    assert g.result.launches["main"].kernel_body_s == pytest.approx(g.kernel_body_s)


def test_b6000_bf16_from_program():
    prog = ex.gemm_program(m=2048, n=2048, k=2048, block_m=128, block_n=128, block_k=32, stages=3, dtype="bf16")
    r = sight.analyze(prog, B6000_ARCH, options=B6000_OPTS)
    with_prog = activity_from_result(r, prog, event_set="b6000")
    without = activity_from_result(r, event_set="b6000")
    assert without.count("tensor_flop") > 0
    assert with_prog.count("tensor_flop_bf16") == pytest.approx(without.count("tensor_flop"))
    assert with_prog.count("tensor_flop") == 0 and without.count("tensor_flop_bf16") == 0


# ---------------------------------------------------------------- B200
def _b200():
    from tilesight.arch.b200 import B200
    return B200().set_to_microbench()


def _b200_gemm(m=4096, n=4096, k=4096):
    return ex.gemm_program(m=m, n=n, k=k, block_m=128, block_n=256, block_k=64, stages=4, dtype="fp16",
                           accumulation_dtype="fp16")


def test_b200_predict_capped_gemm():
    arch, prog = _b200(), _b200_gemm(8192, 8192, 8192)
    p = predict(prog, arch, options=OPTS, data="gaussian", useful_tensor_flops=2.0 * 8192 ** 3)
    assert p.solution.limited_by == "board"
    assert 1.0e9 < p.solution.f_target_hz < 1.7e9
    assert p.solution.f_eff_hz < p.solution.f_target_hz
    z = predict(prog, arch, options=OPTS, data="zero", useful_tensor_flops=2.0 * 8192 ** 3)
    assert z.solution.f_target_hz > p.solution.f_target_hz             # zero operands draw less: a higher clock


def test_b200_cuda_work_is_booked_in_lanes():
    """B200 has no per-pipe CUDA cores: its `cuda` demand is per lane already (elements x operations), so fma_lane is
    the lane-operation count, not 32 x it.  Non-causal FA4, one head, s = 1024: per score element max, sub, add and a
    convert (half a lane: F2FP packs two), per O element and kv block one rescale multiply, one normalize at the end."""
    arch = _b200()
    for d in (64, 128):
        prog = ex.fa4_wasp_program(batch=1, heads=1, kv_heads=1, seq_len=1024, head_dim=d, causal=False, q_stages=2,
                                   kv_stages=3)
        r = sight.analyze(prog, arch, options=OPTS)
        a = activity_from_result(r, prog, event_set="b200")
        scores = 1024.0 * 1024.0
        assert a.count("sfu_op") == pytest.approx(scores)
        assert a.count("fma_lane") == pytest.approx(scores * 3.5 + scores * d / 128 + 1024 * d)


