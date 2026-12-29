"""AsyncLatencyModel.load_completion: "mean" (default, unchanged) vs "last_line" (a tile load waits for its last line)."""

from dataclasses import replace

import pytest

from tilesight.program.contract import ContractError
from tilesight.program.latency_model import B200_LATENCY, H200_SXM_LATENCY, LINE_BYTES


def test_default_is_mean_and_digest_unchanged():
    for lat in (H200_SXM_LATENCY, B200_LATENCY):
        assert lat.load_completion == "mean"
        assert "load_completion" not in lat.canonical()
        m = 0.05
        expect = (lat.load_hit_cycles + m * (lat.load_miss_cycles - lat.load_hit_cycles)
                  + 32768 / lat.load_bytes_per_cycle + lat.handoffs_per_load * lat.handoff_cycles)
        assert lat.load_cycles(32768, m) == pytest.approx(expect, rel=0, abs=0)


def test_last_line_formula():
    lat = replace(B200_LATENCY, load_completion="last_line")
    assert lat.canonical()["load_completion"] == "last_line"
    assert lat.digest != B200_LATENCY.digest
    tail = 32768 / lat.load_bytes_per_cycle + lat.handoffs_per_load * lat.handoff_cycles
    # no misses / all misses: the two rules agree
    assert lat.load_cycles(32768, 0.0) == pytest.approx(B200_LATENCY.load_cycles(32768, 0.0))
    assert lat.load_cycles(32768, 1.0) == pytest.approx(B200_LATENCY.load_cycles(32768, 1.0))
    # 256 lines, 5 % misses: P(any line misses) = 1 - 0.95 ** 256
    p = 1.0 - 0.95 ** (32768 / LINE_BYTES)
    assert lat.load_cycles(32768, 0.05) == pytest.approx(
        lat.load_hit_cycles + p * (lat.load_miss_cycles - lat.load_hit_cycles) + tail)
    assert lat.load_cycles(32768, 0.05) > B200_LATENCY.load_cycles(32768, 0.05)
    # a single line: P = miss fraction, the two rules agree
    assert lat.load_cycles(LINE_BYTES, 0.3) == pytest.approx(B200_LATENCY.load_cycles(LINE_BYTES, 0.3))


def test_unknown_rule_rejected():
    with pytest.raises(ContractError):
        replace(B200_LATENCY, load_completion="max")
