"""Standalone collectives on one NVSwitch node: byte counts, fixed terms and limits."""
import pytest

from tilesight.distributed import B200_NVLINK, H200_NVLINK, all_reduce_nvls, switch_collective

SIZE = 8 << 30


@pytest.mark.parametrize("p", [H200_NVLINK, B200_NVLINK])
def test_formulas(p):
    link = p.link_gbs * 1e9
    assert switch_collective(p, "all_gather", SIZE) == pytest.approx(32.5e-6 + SIZE / link)
    assert switch_collective(p, "all_to_all", SIZE) == pytest.approx(32.5e-6 + SIZE * 7 / 8 / link)
    assert switch_collective(p, "reduce_scatter", SIZE) == pytest.approx(
        37.5e-6 + SIZE / link + SIZE / 4 / (p.hbm_gbs * 1e9))
    assert switch_collective(p, "all_reduce", SIZE) == pytest.approx(all_reduce_nvls(p, SIZE, 8))


def test_fixed_terms():
    for op, hops in (("all_gather", 1), ("all_to_all", 1), ("reduce_scatter", 3), ("all_reduce", 0)):
        bare = switch_collective(H200_NVLINK, op, SIZE, launch_s=0., hop_s=0.)
        assert switch_collective(H200_NVLINK, op, SIZE) - bare == pytest.approx(30e-6 + hops * 2.5e-6)


def test_invalid():
    with pytest.raises(ValueError):
        switch_collective(H200_NVLINK, "broadcast", SIZE)
    with pytest.raises(ValueError):
        switch_collective(H200_NVLINK, "all_gather", 12, 8)
    with pytest.raises(ValueError, match="matching"):
        switch_collective(H200_NVLINK, "all_reduce", SIZE, 4)
    with pytest.raises(ValueError):
        switch_collective(H200_NVLINK, "all_gather", SIZE, launch_s=-1.)
