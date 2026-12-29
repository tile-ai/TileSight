"""Consecutive work units on one SM: segments, overlap rules and max-min fair sharing."""

import json

import pytest

import tilesight as sight
from tilesight.arch.h200_sxm import H200_SXM
from tilesight import examples as ex
from tilesight.program.builder import tiles
from tilesight.program.contract import ContractError, Persistent, UnitPipeline
from tilesight.program.latency_model import H200_SXM_LATENCY
from tilesight.program.snapshot import program_from_snapshot, program_to_snapshot
from tilesight.program.spatial import list_schedule, persistent_schedule
from tilesight.program.unit_pipeline import SlotPipeline, UnitProfile, segment_speeds

PREFETCH = UnitPipeline(producer_prefetch=True)
PINGPONG = UnitPipeline(producer_prefetch=True, accumulators=2)


def _run(pipeline, profile, units, sharing="older_first"):
    pipe = SlotPipeline(pipeline, sharing=sharing)
    for _ in range(units):
        pipe.append(profile)
    return pipe, pipe.finish()


def test_unit_pipeline_validation_and_canonical_form():
    assert UnitPipeline().canonical() == {"producer_prefetch": False, "accumulators": 1}
    with pytest.raises(ContractError):
        UnitPipeline(accumulators=0)
    with pytest.raises(ContractError):
        UnitPipeline(producer_prefetch=1)


def test_max_min_fair_shares():
    speeds = segment_speeds({"a": (("ddr", 0.3),), "b": (("ddr", 0.9),)}, "fair")
    assert speeds["a"] == pytest.approx(1.0)                 # below the fair share: served in full
    assert speeds["b"] == pytest.approx(0.7 / 0.9)           # the rest of the capacity
    speeds = segment_speeds({"a": (("ddr", 1.0), ("l2", 0.2)), "b": (("ddr", 1.0),), "c": (("l2", 0.5),)}, "fair")
    assert speeds["a"] == pytest.approx(0.5)                 # the scarcest resource sets the speed
    assert speeds["c"] == pytest.approx(1.0)
    assert segment_speeds({"a": (("ddr", 0.5),), "b": (("ddr", 0.5),)}, "fair") == {"a": 1.0, "b": 1.0}


def test_older_first_shares():
    speeds = segment_speeds({(1, 0): (("ddr", 0.9),), (0, 3): (("ddr", 0.3),)})
    assert speeds[(0, 3)] == pytest.approx(1.0)              # the earlier unit takes what it needs
    assert speeds[(1, 0)] == pytest.approx(0.7 / 0.9)        # the later one what is left
    speeds = segment_speeds({(0, 2): (("l2", 1.0), ("tensor", 0.8)), (1, 0): (("l2", 0.8), ("tma", 0.4)),
                             (2, 0): (("tma", 0.4),)})
    assert speeds[(1, 0)] == 0.0                             # waits for L2
    assert speeds[(2, 0)] == pytest.approx(1.0)              # only actual use is subtracted: TMA is still free
    with pytest.raises(ValueError):
        segment_speeds({"a": ()}, "sideways")


def test_a_shared_resource_is_not_used_twice():
    on_ddr = UnitProfile.build(10.0, lead_s=3.0, tail_s=5.0, rates={"lead": {"ddr": 1.0}, "tail": {"ddr": 1.0}})
    apart = UnitProfile.build(10.0, lead_s=3.0, tail_s=5.0, rates={"lead": {"tma": 1.0}, "tail": {"ddr": 1.0}})
    pipe, end = _run(PREFETCH, on_ddr, 2)
    assert end == pytest.approx(20.0)                        # the lead can only use DDR the tail leaves
    assert pipe.ends[0][3] == pytest.approx(10.0)            # older first: the tail keeps its speed, the lead waits
    pipe, end = _run(PREFETCH, on_ddr, 2, sharing="fair")
    assert end == pytest.approx(20.0)
    assert pipe.ends[0][3] == pytest.approx(13.0)            # fair: 3 of the tail's 5 at half speed, then 2 alone
    assert _run(PREFETCH, apart, 2)[1] == pytest.approx(17.0)


def test_ping_pong_runs_one_tail_under_the_next_main_part():
    main_longer = UnitProfile.build(10.0, tail_s=4.0)        # main 6, tail 4
    assert _run(PREFETCH, main_longer, 4)[1] == pytest.approx(40.0)
    pipe, end = _run(PINGPONG, main_longer, 4)
    assert end == pytest.approx(4 * 6.0 + 4.0)               # one unit per main part
    assert [round(pipe.starts[k][1], 9) for k in range(4)] == [0.0, 6.0, 12.0, 18.0]
    tail_longer = UnitProfile.build(8.0, tail_s=5.0)         # main 3, tail 5: one epilogue stream per SM
    pipe, end = _run(PINGPONG, tail_longer, 4)
    assert end == pytest.approx(3.0 + 4 * 5.0)
    assert [round(pipe.starts[k][3], 9) for k in range(4)] == [3.0, 8.0, 13.0, 18.0]
    assert _run(UnitPipeline(True, 4), tail_longer, 4)[1] == pytest.approx(23.0)


def test_without_prefetch_units_run_back_to_back():
    profile = UnitProfile.build(10.0, lead_s=3.0, tail_s=4.0)
    for pipeline in (UnitPipeline(), UnitPipeline(False, 2)):
        pipe, end = _run(pipeline, profile, 3)
        assert end == pytest.approx(30.0)
        assert [pipe.unit_span(k) for k in range(3)] == [(0.0, 10.0), (10.0, 20.0), (20.0, 30.0)]


def test_spatial_schedules_without_a_pipeline_are_unchanged():
    costs = {"a": 4.0, "b": 7.0}
    groups = ["a", "b", "b", "a", "b"]
    plain = list_schedule(groups, costs, slots=2)
    declared = list_schedule(groups, costs, slots=2, pipeline=UnitPipeline())
    assert declared.kernel_body_s == pytest.approx(plain.kernel_body_s)
    assert [row[:3] for row in declared.unit_timeline] == [row[:3] for row in plain.unit_timeline]
    persistent = Persistent(partitions=(((0, 3),), ((3, 5),)))
    assert persistent_schedule(groups, costs, persistent, 2, pipeline=PINGPONG).kernel_body_s == pytest.approx(
        persistent_schedule(groups, costs, persistent, 2).kernel_body_s)   # no segments known: nothing overlaps


def _gemm(**kw):
    args = dict(m=4096, n=4096, k=1024, block_m=128, block_n=256, block_k=64, stages=4, dtype="bf16",
                tensor_wait_depth=1)
    args.update(kw)
    return ex.gemm_program(**args)


def _body(program, options=None):
    options = options or sight.Options(cache="fast", ii_mode="periodic_best")
    result = sight.analyze(program, H200_SXM().set_to_microbench(), options=options,
                        context=sight.Context(latency_model=H200_SXM_LATENCY))
    return result.launches["main"]


def test_gemm_declared_pipelines():
    option = _body(_gemm(), sight.Options(cache="fast", ii_mode="periodic_best", unit_overlap="producer_prefetch"))
    declared = _body(_gemm(unit_pipeline=PREFETCH))
    none = _body(_gemm())
    pingpong = _body(_gemm(unit_pipeline=ex.cutlass_sm90_unit_pipeline("..._warpspecialized_pingpong_epi_tma")))
    assert declared.kernel_body_s == pytest.approx(option.kernel_body_s)
    assert pingpong.kernel_body_s < declared.kernel_body_s < none.kernel_body_s
    assert "unit_pipeline(producer_prefetch, accumulators=2, older_first)" in pingpong.spatial_scope
    fair = _body(_gemm(unit_pipeline=PINGPONG), sight.Options(cache="fast", ii_mode="periodic_best", unit_sharing="fair"))
    assert fair.spatial_scope.endswith("accumulators=2, fair)") and fair.kernel_body_s != pingpong.kernel_body_s
    one_wave = _gemm(m=1024, n=1024)                         # 32 tiles on 132 SMs: one unit per slot
    assert _body(one_wave).kernel_body_s == pytest.approx(_body(_gemm(m=1024, n=1024, unit_pipeline=PINGPONG))
                                                          .kernel_body_s)
    assert ex.cutlass_sm90_unit_pipeline("cutlass3x_sm90_..._warpspecialized_cooperative_epi_tma") == PREFETCH
    assert ex.cutlass_sm90_unit_pipeline("nvjet_hsh_128x256_64x4_1x2_h_bz_coopA_NNT") is None
    assert [ex.sm100_accumulator_stages(*tile) for tile in
            ((256, 256, 2), (128, 256, 2), (128, 128, 2), (256, 128, 2), (64, 128, 1))] == [2, 4, 4, 4, 4]


def test_gemm_unit_profile_segments():
    from tilesight.program import analysis as A

    seen = []
    original = A.unit_profile

    def spy(*args, **kwargs):
        seen.append(original(*args, **kwargs))
        return seen[-1]

    A.unit_profile = spy
    try:
        _body(_gemm(unit_pipeline=PREFETCH))
    finally:
        A.unit_profile = original
    profile = seen[0]
    bounds = profile.bounds_s
    assert all(a <= b for a, b in zip(bounds, bounds[1:]))
    assert 0.0 < bounds[1] < bounds[2] <= bounds[3] < bounds[4]   # lead, producer-free point, tail all found
    assert all(0.0 < rate <= 1.0 for rates in profile.rates for _r, rate in rates)
    assert {"tma", "ddr"} <= {r for r, _rate in profile.rates[0]}
    assert "tensor" in {r for r, _rate in profile.rates[1]}


def test_snapshot_round_trip_keeps_the_unit_pipeline():
    program = _gemm(unit_pipeline=PINGPONG)
    data = json.loads(json.dumps(program_to_snapshot(program)))
    assert program_from_snapshot(data).launches[0].unit_pipeline == PINGPONG
    assert "unit_pipeline" not in json.dumps(program_to_snapshot(_gemm()))


def test_history_accounts_for_every_segment():
    profile = UnitProfile.build(10.0, lead_s=3.0, tail_s=5.0, rates={"lead": {"ddr": 1.0}, "tail": {"ddr": 1.0}})
    pipe = SlotPipeline(PREFETCH, record=True)
    for _ in range(3):
        pipe.append(profile)
    pipe.finish()
    done = {}
    for a, b, active in pipe.history:
        for k, seg, speed in active:
            done[(k, seg)] = done.get((k, seg), 0.0) + speed * (b - a)
    for (k, seg), work in done.items():
        assert work == pytest.approx(profile.lengths_s[seg])
    segment_limits = __import__("tilesight.program.unit_pipeline",
                                fromlist=["segment_limits"]).segment_limits
    active = {"a": (("ddr", 1.0), ("l2", 0.1)), "b": (("ddr", 1.0),)}
    assert segment_limits(active, "fair")["a"] == (pytest.approx(0.5), "ddr")
    assert segment_limits(active) == {"a": (1.0, None), "b": (0.0, "ddr")}


def _gemm_prefetch_options():
    return sight.Options(cache="fast", ii_mode="periodic_best", unit_overlap="producer_prefetch")


def test_unit_swimlane_data_and_page(tmp_path):
    from tilesight.program import unit_swimlane as us

    arch = H200_SXM().set_to_microbench()
    data = us.unit_pipeline_data(_gemm(), arch, options=_gemm_prefetch_options(),
                                 context=sight.Context(latency_model=H200_SXM_LATENCY))
    json.dumps(data)
    labels = [item["rule"] for item in data["rules"]]
    assert labels[0] == us.TIME_SHIFT
    assert labels[1] == dict(PREFETCH.canonical(), sharing="older_first")
    assert labels[2] == dict(PINGPONG.canonical(), sharing="older_first")
    assert data["rules"][1]["this_launch"] and data["launch_pipeline"] == PREFETCH.canonical()
    shift, one, two = data["rules"]
    assert max(shift["peak_use"].values()) > 1.0                     # the old rule used a share more than once
    for item in (one, two):
        assert max(item["peak_use"].values()) <= 1.0 + 1e-9
        for unit in item["units"]:
            names = [segment["name"] for segment in unit["segments"]]
            assert names == sorted(names, key=["lead", "main_a", "main_b", "tail"].index)
            for segment in unit["segments"]:
                covered = sum(b - a for a, b, _speed, _limit in segment["pieces"])
                assert covered == pytest.approx(segment["end_s"] - segment["start_s"])
    assert two["unit_spacing_s"] < one["unit_spacing_s"] < data["unit_s"]
    assert shift["unit_spacing_s"] == pytest.approx(data["unit_s"] - data["profile"]["bounds_s"][1])
    page = us.render_unit_pipeline_html(data)
    assert page.startswith("<!doctype html>") and page.count("<svg") == 6 and 'class="over"' in page
    fragment = us.render_unit_pipeline_html(data, standalone=False)
    assert fragment.startswith("<title>") and "<body" not in fragment
    out = tmp_path / "units.html"
    assert us.main(["--example", "gemm_program", "--kw", "m=4096", "--kw", "n=2048", "--kw", "k=512",
                    "--kw", "block_n=256", "--kw", "dtype=bf16", "--rule", "1", "--rule", "2@fair",
                    "-o", str(out)]) == 0
    assert out.read_text().count("<svg") == 4 and "fair shares" in out.read_text()


def test_perfetto_puts_overlapping_units_on_lanes_with_segments():
    from tilesight.program.perfetto import perfetto_trace

    result = sight.analyze(_gemm(unit_pipeline=PINGPONG), H200_SXM().set_to_microbench(),
                        options=sight.Options(cache="fast", ii_mode="periodic_best"),
                        context=sight.Context(latency_model=H200_SXM_LATENCY))
    events = [e for e in perfetto_trace(result)["traceEvents"] if e.get("pid") == 1 and e.get("ph") == "X"]
    units = [e for e in events if e["cat"] == "spatial"]
    segments = [e for e in events if e["cat"] == "unit_segment"]
    assert segments and {e["name"] for e in segments} <= {"lead", "main_a", "main_b", "tail", "tail_wave"}
    by_tid = {}
    for e in sorted(units, key=lambda e: e["ts"]):
        by_tid.setdefault(e["tid"], []).append(e)
    for track in by_tid.values():                                   # no partial overlap on one track
        for first, second in zip(track, track[1:]):
            assert first["ts"] + first["dur"] <= second["ts"] + 1e-6
    assert len(by_tid) > len(result.launches["main"].slot_completion_s)   # extra lanes were needed
    for seg in segments:
        unit = next(u for u in units if u["tid"] == seg["tid"] and u["args"]["work_unit"] == seg["args"]["work_unit"])
        assert unit["ts"] - 1e-6 <= seg["ts"] and seg["ts"] + seg["dur"] <= unit["ts"] + unit["dur"] + 1e-6


def _profiles(result, launch="main"):
    profiles = dict(result.launches[launch].provenance)["unit_profiles"]
    return {group: UnitProfile.from_dict(data) for group, data in profiles}


def test_producer_free_point_is_the_tail_start_when_loads_have_no_start():
    # resource_ii gives the loop body's loads no start, while the prologue's load_Q has one: the producer is free
    # only at U - t (design section 1), not right after load_Q
    arch = H200_SXM().set_to_microbench()
    program = ex.fa3_program(batch=1, heads=2, seq_len=1024, causal=True)
    result = sight.analyze(program, arch, options=sight.Options(cache="fast", ii_mode="resource_ii",
                                                          unit_overlap="producer_prefetch"))
    profiles = _profiles(result).values()
    assert any(profile.bounds_s[3] > profile.bounds_s[1] for profile in profiles)
    for profile in profiles:
        assert profile.bounds_s[2] == pytest.approx(profile.bounds_s[3])


def _gemm_epilogue(after_loop, pipeline):
    kb = sight.KernelBuilder("main", grid={"n": 16, "m": 32}, threads=384, unit_pipeline=pipeline)
    A, B = kb.tensor("A", (4096, 1024), "bf16"), kb.tensor("B", (1024, 4096), "bf16")
    C = kb.tensor("C", (4096, 4096), "bf16")
    A_s, B_s = kb.shared("A_s", (128, 64), "bf16", stages=4), kb.shared("B_s", (64, 256), "bf16", stages=4)
    acc, out = kb.fragment("acc", (128, 256), "fp32", carried=True), kb.fragment("out", (128, 256), "bf16")

    def epilogue():
        kb.cast(acc, out, name="cast", actor="epilogue")
        kb.copy(out, C[tiles("m"), tiles("n")], name="store_C", engine="ldst", actor="epilogue")

    with kb.loop("k", 16, stages=4) as loop:
        kb.copy(A[tiles("m"), tiles("k")], A_s, name="load_A")
        kb.copy(B[tiles("k"), tiles("n")], B_s, name="load_B")
        kb.gemm(A_s, B_s, acc, name="mma")
        if not after_loop:
            with loop.epilogue():
                epilogue()
    if after_loop:
        epilogue()
    return kb.program(name="gemm")


def test_lead_and_tail_are_measured_in_the_unit():
    arch, options = H200_SXM().set_to_microbench(), sight.Options(cache="fast", ii_mode="periodic_best")
    # an epilogue written after the loop is the same tail as one in loop.epilogue(): ping-pong overlaps it
    inside, after = (sight.analyze(_gemm_epilogue(flag, PINGPONG), arch, options=options) for flag in (False, True))
    assert _profiles(after)["default"].bounds_s == pytest.approx(_profiles(inside)["default"].bounds_s)
    assert after.launches["main"].kernel_body_s == pytest.approx(inside.launches["main"].kernel_body_s)
    cooperative = sight.analyze(_gemm_epilogue(True, PREFETCH), arch, options=options)
    assert after.launches["main"].kernel_body_s < 0.95 * cooperative.launches["main"].kernel_body_s
    # two loops in a row: the lead ends at the first loop's first compute, the tail is the second loop's drain
    prefetch = sight.Options(cache="fast", ii_mode="periodic_best", unit_overlap="producer_prefetch")
    result = sight.analyze(ex.rms_norm_program(), arch, options=prefetch)
    first, last = (result.regions["main/" + loop].groups[0] for loop in ("k", "k2"))
    bounds = _profiles(result)["default"].bounds_s
    assert bounds[1] == pytest.approx(dict(first.ii.witness)["sum_squares"])
    assert bounds[4] - bounds[3] == pytest.approx(last.drain_s)
    # no loop: the leading loads are the lead
    result = sight.analyze(ex.elementwise_add_program(m=1024, n=1024), arch, options=prefetch)
    loads = sum(result.ops[path].cost_groups[0].completion_latency_s for path in ("main/load_A", "main/load_B"))
    assert [p.bounds_s[1] for p in _profiles(result).values()] == [pytest.approx(loads)]


def test_perfetto_keeps_the_work_unit_processes_next_to_unit_segments():
    from tilesight.program.perfetto import perfetto_trace

    result = sight.analyze(_gemm(unit_pipeline=PINGPONG), H200_SXM().set_to_microbench(),
                        options=sight.Options(cache="fast", ii_mode="periodic_best"))
    events = perfetto_trace(result)["traceEvents"]
    names = [e["args"]["name"] for e in events if e.get("ph") == "M" and e.get("name") == "process_name"]
    assert names == ["main spatial", "main work unit [default]"]
    assert any(e.get("cat") == "unit_segment" for e in events)
    assert any(e.get("pid") == 2 and e.get("ph") == "X" for e in events)
