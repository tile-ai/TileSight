"""Freeze enough steady-state WS rounds to identify every staged barrier slot."""

import math
from functools import cache

from tools.tileops_cases.core import load_suite


@cache
def _cases():
    suite, _ = load_suite()
    return {case["id"]: case for case in suite["cases"]}


def _require_two_observations(case, reduction_extent, *, block_k=None, num_stages=None):
    tile = case["builder"]["tir_arguments"]
    block_k = tile.get("block_k", block_k)
    num_stages = tile.get("num_stages", num_stages)
    rounds = math.ceil(reduction_extent / block_k)
    assert rounds >= 2 * num_stages, (case["id"], rounds, num_stages)


def test_convolution_ws_fixtures_cover_each_staged_slot_twice():
    cases = _cases()

    case = cases["conv1d_kernel-explicit-f16"]
    args = case["builder"]["arguments"]
    _require_two_observations(case, args["c_in"] * args["kernel_l"])

    case = cases["conv1d_pointwise_kernel-explicit-f16"]
    _require_two_observations(case, case["builder"]["arguments"]["c_in"])

    case = cases["conv2d_1x1_kernel-explicit-f16"]
    _require_two_observations(case, case["builder"]["arguments"]["c_in"])

    case = cases["group_conv2d_kernel-explicit-f16"]
    args = case["builder"]["arguments"]
    _require_two_observations(case, args["c_in_g"] * args["kernel_h"] * args["kernel_w"])


def test_shared_expert_ws_fixtures_cover_each_staged_slot_twice_before_drain():
    for case_id in ("shared-expert-dense-gate-up", "shared-expert-dense-down"):
        case = _cases()[case_id]
        spec = case["builder"]["record_arguments"]["spec"]["fields"]
        rounds = math.ceil(spec["shape_k"] / spec["block_k"])
        # The final generation can be a one-time drain.  Keep two recurring
        # observations per slot before that boundary generation.
        assert rounds >= 3 * spec["num_stages"], (case_id, rounds, spec["num_stages"])


def _sliding_rounds(case):
    args = case["builder"]["arguments"]
    tile = case["builder"]["tir_arguments"]
    assert args["is_causal"] is False
    # The representative-CTA contract chooses bx=0.  A right window makes the
    # first CTA a steady-state periodic fixture instead of a causal boundary.
    sequence = args.get("seq_len", args.get("total_k"))
    k_end = math.ceil(min(sequence, tile["block_m"] + args["window_size_right"]) /
                      tile["block_n"])
    k_start = max(0, -args["window_size_left"]) // tile["block_n"]
    return k_end - k_start


def test_sliding_ws_fixtures_expose_steady_state_to_the_representative_cta():
    cases = _cases()
    for case_id in ("attention-sliding-f16-s8192", "attention-sliding-varlen-s8192"):
        case = cases[case_id]
        stages = case["builder"]["tir_arguments"]["num_stages"]
        assert _sliding_rounds(case) >= 2 * stages
