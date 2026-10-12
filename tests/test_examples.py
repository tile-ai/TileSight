"""The examples end to end: compiled facts and estimates (H200_SXM, set_to_microbench, TileSight 75428c4)."""

import pytest

from conftest import example_profile, needs_tilesight

pytestmark = needs_tilesight

# Estimates are regression values of this model, not accuracy claims; see docs/validation.md.
ESTIMATES_US = {"gemm": 1765.157, "gemm_pipelined": 1765.15, "gqa": 447.054, "gelu": 64.881, "sum": 37.079}


@pytest.mark.parametrize("name", sorted(ESTIMATES_US))
def test_estimate(name):
    profile = example_profile(name)
    assert profile.status == "complete", profile.refusal
    assert profile.estimate.kernel_body_s * 1e6 == pytest.approx(ESTIMATES_US[name], rel=1e-4)


def test_hand_written_warp_specialized_gemm():
    payload = example_profile("gemm").payload()
    launch, residency = payload["launch"], payload["residency"]
    assert launch["grid"] == {"bx": 64, "by": 64} and launch["threads"] == 256
    assert launch["roles"] == ["producer", "consumer"] and set(launch["mechanisms"]) == {"tma", "wgmma"}
    assert launch["dynamic_shared_bytes"] == 3 * (128 * 64 + 128 * 64) * 2
    buffers = payload["program"]["buffers"]
    assert buffers["a_smem"]["slots"] == 3 and buffers["b_smem"]["slots"] == 3
    (loop,) = payload["loops"]
    assert loop["trips"] == 128
    assert residency["ctas_per_sm"] == 1 and residency["limiting"] == ["registers"]


def test_compiler_scheduled_gemm_gets_the_compilers_schedule():
    """The source says 256 threads; on sm_90 the compiler adds a producer warpgroup and uses TMA."""

    payload = example_profile("gemm_pipelined").payload()
    launch = payload["launch"]
    assert launch["threads"] == 384 and launch["roles"] == ["producer", "consumer"]
    loads = [op for item in payload["program"]["items"] if "loop" in item for op in item["body"] if op["kind"] == "load"]
    assert [op["engine"] for op in loads] == ["tma", "tma"] and {op["role"] for op in loads} == {"producer"}
    assert payload["program"]["buffers"]["As"]["slots"] == 3


def test_attention_roles_and_barriers():
    payload = example_profile("gqa").payload()
    launch = payload["launch"]
    assert launch["threads"] == 384 and launch["roles"] == ["producer", "consumer", "consumer1"]
    assert launch["bindings"] == {"seq_len_kv": 8192, "seq_len_q": 8192}
    (loop,) = payload["loops"]
    assert loop["trips"] == 64
    items = payload["program"]["items"]
    barriers = [item["barriers"] for item in items if "loop" in item]
    assert barriers and barriers[0], "named barriers between the two consumers become schedule hints"


@pytest.mark.parametrize("name,ctas,threads,resident,registers", [
    ("sum", 4096, 128, 6, 76), ("gelu", 32768, 128, 12, 40)])
def test_memory_bound_kernels(name, ctas, threads, resident, registers):
    payload = example_profile(name).payload()
    assert payload["estimate"]["work_units"] == ctas and payload["launch"]["threads"] == threads
    assert payload["residency"]["ctas_per_sm"] == resident
    if payload["residency"]["registers_per_thread"] is not None:   # needs nvcc
        assert payload["residency"]["registers_per_thread"] == registers
    kinds = {d["kind"]: d for d in payload["diagnoses"]}
    assert kinds["pipeline_bottleneck"]["values"]["kernel_utilization"]["ddr"] > 0.8


def test_every_diagnosis_is_present_and_typed():
    payload = example_profile("gemm").payload()
    kinds = [d["kind"] for d in payload["diagnoses"]]
    assert kinds == ["pipeline_bottleneck", "compute_io_overlap", "transfer_anomaly", "cache_utilization",
                     "load_imbalance", "load_imbalance", "latency_exposure", "model_deviation"]
    assert all(d["status"] in ("detected", "not_detected", "inconclusive", "not_evaluated") for d in payload["diagnoses"])
    cache = next(d for d in payload["diagnoses"] if d["kind"] == "cache_utilization")
    assert cache["status"] == "detected" and cache["values"]["dram_refetch_ratio"]["b"] > 30
