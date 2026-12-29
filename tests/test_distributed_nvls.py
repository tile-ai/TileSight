"""Regression checks for the explicit, single-node BF16x2 NVLS timing path."""
from dataclasses import replace
import math

import pytest

from tilesight.distributed import (
    B200_NVLINK, H200_NVLINK, B200_NVLS_8, H200_NVLS_8, NVLSService, all_reduce_nvls,
)


@pytest.mark.parametrize("r,w,us", [
    (8, 0, 11773.888397216797), (0, 8, 11968.874549865723),
    (6, 2, 9688.946723937988), (2, 6, 10487.464427947998),
])
def test_calibration_recovers_inputs(r, w, us):
    assert B200_NVLS_8.time_s(r << 30, w << 30) == pytest.approx((us - 30) * 1e-6)


@pytest.mark.parametrize("r,w,us", [
    (8, 0, 23515.839385986328), (0, 8, 22933.927536010742),
    (6, 2, 19057.6904296875), (2, 6, 19195.432662963867),
])
def test_h200_calibration_recovers_inputs(r, w, us):
    assert H200_NVLS_8.time_s(r << 30, w << 30) == pytest.approx((us - 30) * 1e-6)


def test_h200_launch_and_body():
    body = H200_NVLS_8.time_s(8 << 30, 8 << 30)
    assert body == pytest.approx(30.853875579833976e-3)
    assert all_reduce_nvls(H200_NVLINK, 8 << 30, 8) == pytest.approx(body + 30e-6)


def test_unseen_equal_amounts_and_launch_accounting():
    body = all_reduce_nvls(B200_NVLINK, 4 << 30, 8, overhead_s=0.)
    assert body == pytest.approx(8976.054306030273e-6)
    assert all_reduce_nvls(B200_NVLINK, 8 << 30, 8) == pytest.approx(2*body + 30e-6)
    # The calibrated rates already include the smaller direction.
    assert body == B200_NVLS_8.time_s(4 << 30, 4 << 30)


@pytest.mark.parametrize("profile,eff", [(B200_NVLINK, 0.74), (H200_NVLINK, 0.85)])
def test_reference_counts_payload_once(profile, eff):
    size = 8 << 20
    seconds = all_reduce_nvls(profile, size, 8, method="nccl_reference")
    assert seconds == pytest.approx(30e-6 + (9 << 20) / (profile.link_gbs * eff * 1e9))
    with pytest.raises(ValueError):
        all_reduce_nvls(profile, size, 8, service=B200_NVLS_8, method="nccl_reference")


def test_no_cross_device_or_cross_rank_fallback():
    for profile, other in [(H200_NVLINK, B200_NVLS_8), (B200_NVLINK, H200_NVLS_8)]:
        with pytest.raises(ValueError, match="matching"):
            all_reduce_nvls(profile, 1024, 8, service=other)
        for override in (None, H200_NVLS_8, B200_NVLS_8):
            with pytest.raises(ValueError, match="matching"):
                all_reduce_nvls(profile, 1024, 4, service=override)
    # Synthetic values exercise the explicit calibration interface only.
    service = NVLSService.from_timings("h200", 8, 1024, reduce_s=8e-6, broadcast_s=8e-6,
                                      r3_w1_s=7e-6, r1_w3_s=7e-6, overhead_s=0.)
    assert all_reduce_nvls(H200_NVLINK, 1024, 8, service=service, overhead_s=0.) == pytest.approx(12e-6)


def test_invalid_inputs():
    for invalid in (dict(c=-1.), dict(b=math.inf), dict(d=math.nan), dict(d=1.36e-12)):
        with pytest.raises(ValueError):
            replace(B200_NVLS_8, **invalid)
    for kw in (dict(overhead_s=-1.), dict(overhead_s=math.nan), dict(method="typo")):
        with pytest.raises(ValueError):
            all_reduce_nvls(B200_NVLINK, 1024, 8, **kw)
    with pytest.raises(ValueError):
        all_reduce_nvls(B200_NVLINK, 8, 8)
    with pytest.raises(ValueError):
        B200_NVLS_8.time_s(-32, 64)
    with pytest.raises(ValueError):
        B200_NVLS_8.time_s(33, 64)


@pytest.mark.parametrize("link", [H200_NVLINK, B200_NVLINK])
def test_all_reduce_follows_the_link_bandwidth(link):
    base = all_reduce_nvls(link, 1 << 30, 8, overhead_s=0.)
    half = all_reduce_nvls(replace(link, link_gbs=link.link_gbs / 2), 1 << 30, 8, overhead_s=0.)
    assert half == pytest.approx(2 * base)
