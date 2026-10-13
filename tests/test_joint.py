"""Joint analysis with a recorded H200 NVL observation of the Sum example."""

import copy
import json

import pytest

from conftest import FIXTURES, example_profile, needs_tilesight
from tilesight_for_tilelang.joint import associate, joint

pytestmark = needs_tilesight


@pytest.fixture(scope="module")
def observation():
    return json.loads((FIXTURES / "sum-h200nvl-observation.json").read_text())


def test_matching_observation_is_adopted(observation):
    import tilelang
    baseline = example_profile("sum")
    if tilelang.__version__ != observation["provenance"]["driver_receipt"]["tilelang_version"]:
        assert associate(baseline, observation) == ["the captured kernel was compiled from different CUDA source"]
        pytest.skip("the observation was compiled by another TileLang version")
    result = joint(baseline, observation)
    record = result.observation
    assert record["association"]["status"] == "matched"
    assert set(record["adopted"]) == {"sm_clock_hz", "traffic_scale", "resident_ctas_per_sm"}
    assert [s["step"].split(" (")[0] for s in record["steps"]] == [
        "compile facts", "measured SM clock 1.7687 GHz", "measured L2/DRAM traffic", "NCU residency 6 CTAs per SM"]
    assert result.baseline_s == baseline.estimate.kernel_body_s
    assert result.estimate.kernel_body_s == pytest.approx(37.90e-6, rel=2e-3)
    comparison = {row["quantity"]: row for row in result.payload()["observation"]["comparison"]}
    assert comparison["DRAM read (bytes)"]["ratio"] == pytest.approx(1.0, rel=1e-6)
    # TileSight fits seven CTAs by their 32 KiB of shared memory; the hardware holds six (registers, reserved memory).
    assert comparison["resident CTAs per SM"]["model"] == 7 and comparison["resident CTAs per SM"]["measured"] == 6
    assert comparison["shared memory per CTA (bytes)"]["model"] == comparison["shared memory per CTA (bytes)"]["measured"]
    assert comparison["register file per CTA (bytes)"]["model"] is None


def test_other_kernel_is_not_adopted(observation):
    other = copy.deepcopy(observation)
    other["metrics"]["grid_x"]["value"] = 2048.0
    other["metrics"]["block_x"]["value"] = 256.0
    result = joint(example_profile("sum"), other)
    problems = result.observation["association"]["problems"]
    assert any("grid of 2048 CTAs" in p for p in problems) and any("256 threads" in p for p in problems)
    assert result.estimate is example_profile("sum").estimate and result.observation["adopted"] == {}
    deviation = next(d for d in result.payload()["diagnoses"] if d["kind"] == "model_deviation")
    assert deviation["status"] == "inconclusive"


def test_a_residency_that_does_not_fit_tilesight_storage_is_not_adopted(observation):
    import tilelang
    if tilelang.__version__ != observation["provenance"]["driver_receipt"]["tilelang_version"]:
        pytest.skip("the observation was compiled by another TileLang version")
    more = copy.deepcopy(observation)
    for name in ("blocks", "registers", "shared_mem", "warps", "barriers"):
        if "cta_limit_" + name in more["metrics"]:
            more["metrics"]["cta_limit_" + name]["value"] = 8.0
    result = joint(example_profile("sum"), more)       # 8 x 32 KiB of shared memory exceed TileSight's 228 KiB
    assert result.observation["adopted"]["resident_ctas_per_sm"].startswith("not adopted")
    assert result.estimate.residency == 7
