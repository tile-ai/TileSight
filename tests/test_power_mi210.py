"""MI210 activity and clock-domain contracts, independently checked against GEMM work / traffic."""
from dataclasses import replace

import pytest

import tilesight as sight
from tilesight.arch.mi210 import MI210
from tilesight.power import Activity, PowerModel, activity_from_result, board_model, predict
from tilesight import examples as ex
from tilesight.program.contract import ExplicitOrder
from tilesight.program.generic_oracle import ArchView


def gemm(dtype="fp16", accumulation_dtype="fp32"):
    return ex.gemm_program(m=512, n=1024, k=256, block_m=128, block_n=128, block_k=32,
                           stages=2, dtype=dtype, accumulation_dtype=accumulation_dtype, threads=256)


def test_mi210_activity_work_and_memory_paths():
    p = gemm()
    r = sight.analyze(p, MI210().set_to_microbench(), options=sight.Options(cache="fast"),
                   context=sight.Context(clock_overrides=(("sm", 1.3e9),)))
    a = activity_from_result(r, p, event_set="mi210")
    t = r.launches["main"].traffic_total
    assert a.count("tensor_fp16_flop") == 2 * 512 * 1024 * 256
    # GEMM's fp32 -> fp16 epilogue has one lane-equivalent conversion per element.
    assert a.count("valu_flop") == 2 * 512 * 1024
    assert a.count("lds_read_byte") == t.smem_read_bytes > 0
    assert a.count("lds_write_byte") == t.smem_write_bytes > 0
    assert a.count("l2_byte") == t.l2_read_request_bytes + t.l2_write_request_bytes
    assert a.count("mem_read_byte") == t.ddr_read_bytes
    assert a.count("mem_write_byte") == 512 * 1024 * 2
    assert a.sm_clock_hz == 1.3e9
    assert a.gap_s == 0
    assert a.active_sms == min(104, 4*8)
    m16 = activity_from_result(r, p, event_set="mi210", mfma_shape=(16,16))
    assert m16.count("tensor_fp16_m16_flop") == a.count("tensor_fp16_flop")
    assert m16.count("tensor_fp16_flop") == 0
    assert m16.tensor_flops == a.tensor_flops


def test_mi210_rejects_uncalibrated_mfma_dtypes_and_fill_paths():
    p = gemm("bf16")
    r = sight.analyze(p, MI210().set_to_microbench(), options=sight.Options(cache="fast"))
    with pytest.raises(ValueError, match="fp16 MFMA"):
        activity_from_result(r, p, event_set="mi210")
    with pytest.raises(ValueError, match="register-mediated"):
        activity_from_result(r, p, event_set="mi210", smem_fill="l2")
    p = gemm(accumulation_dtype="fp16")
    r = sight.analyze(p, MI210().set_to_microbench(), options=sight.Options(cache="fast"))
    with pytest.raises(ValueError, match="fp32 MFMA accumulation"):
        activity_from_result(r, p, event_set="mi210")


def test_mi210_registered_prediction_is_self_consistent():
    model = PowerModel.load("mi210")
    pred = predict(gemm(), MI210().set_to_microbench(), options=sight.Options(cache="fast"), data="uniform")
    assert 0 < pred.f_eff_hz < pred.solution.f_target_hz <= model.f_max_hz
    assert pred.f_eff_hz + model.clock_loss(pred.activity) == pytest.approx(pred.solution.f_target_hz, abs=1e5)
    assert 0 < pred.power_w <= model.p_set_w + 1
    assert pred.kernel_body_s == pred.result.launches["main"].kernel_body_s
    assert pred.to_dict()["power_w"] == pred.power_w


def test_mi210_refines_duration_grid_at_a_bottleneck_transition():
    # The coarse grid previously returned >310 W under a 300.7 W setpoint.
    # This checks numerical closure, with no measured kernel values in the test.
    p = ex.gemm_program(m=64, n=11008, k=4096, block_m=32, block_n=128, block_k=64,
                        stages=2, dtype="fp16", accumulation_dtype="fp32", threads=128,
                        mapper=ExplicitOrder(tuple((m,n) for n in range(86) for m in range(2)), "grouped_m8"))
    opts = sight.Options(cache="fast", cache_sample_budget=256, ii_mode="resource_ii", unit_overlap="none")
    arch = MI210().set_to_microbench()
    pred = predict(p, arch, options=opts, data="uniform", gap_s=8.8e-6)
    direct = predict(p, arch, options=opts, data="uniform", gap_s=8.8e-6, exact=True)
    model = PowerModel.load("mi210")
    assert pred.f_eff_hz == pytest.approx(direct.f_eff_hz, abs=1e6)
    assert abs(pred.power_w - model.p_set_w) <= 0.5
    assert abs(pred.f_eff_hz + model.clock_loss(pred.activity) - pred.solution.f_target_hz) <= 2.5e5


def test_mi210_l2_follows_core_but_hbm_does_not():
    arch = MI210().set_to_microbench()
    for f in (1.0e9, 1.5e9):
        v = ArchView.from_arch(arch, sight.Context(clock_overrides=(("sm", f),)))
        assert v.l2_bandwidth == pytest.approx(32.837 * 104 * f)
        assert v.ddr_bandwidth == arch.ddr_bandwidth
    v = ArchView.from_arch(arch, sight.Context(clock_overrides=(("sm", 1.5e9), ("l2", 0.9e9))))
    assert v.l2_bandwidth == pytest.approx(32.837 * 104 * 0.9e9)
    assert ArchView.from_arch(arch, sight.Context()).l2_bandwidth == arch.l2_bandwidth


def clock_loss_model():
    m = board_model("mi210_test", p_cap_w=10000, eta=1, f_ref_hz=1.7e9, f_ceiling_hz=1.7e9,
                    p_const_w=60, p_leak_w=0, k_temp_w_per_c=0, t_ref_c=50, c_chip=0, c_sm=0,
                    e_core={"valu_flop": 1e-12}, e_mem={}, vf_slope=0, event_set="mi210")
    return replace(m, clock_loss_hz=10e6, clock_loss_per_sm_hz=1e6,
                   clock_loss_per_event=(("valu_flop", 2e-6),),
                   clock_loss_data_factors=(("zero", (("valu_flop", 0.5),)),))


def test_activity_clock_loss_has_an_analytic_compute_bound_solution():
    m = clock_loss_model()
    a = Activity(duration_s=1e-3, sm_clock_hz=1.5e9, active_sms=10, events=(("valu_flop", 2e11),))
    at = lambda f: replace(a, duration_s=a.duration_s * a.sm_clock_hz / f, sm_clock_hz=f)
    s = m.solve(at)
    expected = (1.7e9-20e6) / (1 + 2e-6 * 2e11 / (1e-3*1.5e9))
    assert s.f_eff_hz == pytest.approx(expected, abs=1e5)
    assert s.f_target_hz == 1.7e9
    assert s.limited_by == "f_max"
    assert m.solve(lambda f: replace(at(f), data="zero")).f_eff_hz > s.f_eff_hz
    assert PowerModel.from_dict(m.to_dict()) == m


def test_activity_clock_loss_keeps_memory_time_clock_independent():
    m = clock_loss_model()
    def at(f):
        return Activity(duration_s=1e-3+1e6/f, sm_clock_hz=f, active_sms=10, events=(("valu_flop", 2e11),))
    s = m.solve(at)
    assert s.f_eff_hz + m.clock_loss(s.activity) == pytest.approx(s.f_target_hz, abs=1e5)
    assert s.power.total_w == pytest.approx(60 + 1e-12 * s.activity.rates()["valu_flop"])
