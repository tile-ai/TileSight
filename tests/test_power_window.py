import pytest

from tilesight.power import PowerModel, launch_times

LIM = dict(limit_w=1000., idle_w=250., window_s=.07)


def test_first_launches_are_fast_and_long_runs_sustained():
    t = launch_times(1e-3, 1300., 1.2e-3, 1000., launches=400, **LIM)
    assert t[0] == 1e-3 and t[-1] == pytest.approx(1.2e-3)
    trip = sum(x for x in t if x == 1e-3)
    assert trip == pytest.approx(.07 * (1000 - 250) / (1300 - 250), abs=1e-3)


def test_kernel_below_the_rated_power_is_never_slowed():
    assert set(launch_times(1e-3, 990., 1e-3, 990., launches=300, **LIM)) == {1e-3}


def test_one_kernel_longer_than_the_window():
    trip = .07 * 750 / 1050
    t, = launch_times(1., 1300., 1.2, 1000., launches=1, **LIM)
    assert t == pytest.approx(trip + (1 - trip) * 1.2)


def test_same_duty_cycle_short_and_long_bursts():
    """B6000, measured clocks: 2344 MHz with bursts of 30 ms every 42 ms, 2186 MHz with 300 ms every 400 ms, 2350 MHz unthrottled"""
    def clock(on, off):
        t = launch_times(on, 745., on * 2350 / 2159, 600., limit_w=600., idle_w=97., window_s=.125, launches=int(4 / (on + off)), gap_s=off)
        return 2350 * on * len(t[3:]) / sum(t[3:])
    assert clock(.03, .012) == pytest.approx(2344, rel=.02)
    assert clock(.3, .1) == pytest.approx(2186, rel=.02)


@pytest.mark.parametrize("on,off", [(.03, .003), (.03, .006), (.01, .004), (.03, .012)])
def test_average_power_of_bursts_stays_at_the_rated_power(on, off):
    t = launch_times(on, 1300., on * 1.2, 1000., launches=200, gap_s=off, **LIM)[50:]
    # a launch of duration x spends a = (1.2 on - x) / .2 at 1300 W and the rest at 1000 W
    energy = sum(1300 * a + 1000 * (x - a) for x in t for a in [(1.2 * on - x) / .2]) + len(t) * off * 250
    assert energy / (sum(t) + len(t) * off) <= 1010


@pytest.mark.parametrize("name", ["b200_feed", "h200_sxm", "b6000"])
def test_calibrations(name):
    m = PowerModel.load(name)
    assert 1.1 < m.p_fast_w / m.p_set_w < 1.5 and .03 < m.window_s < .2 and 50 < m.p_idle_w < .4 * m.p_set_w
    assert m.short_window().p_set_w == m.p_fast_w
    assert PowerModel.from_dict(m.to_dict()) == m
    with pytest.raises(ValueError):
        PowerModel.load("mi210").short_window()


def test_distributed_kernel_run():
    from tilesight.distributed import Node
    from tilesight.examples.distributed_gemm import tk_ag_gemm
    node = Node("b200", ranks=8)
    program, comm, args = tk_ag_gemm(node, 4096, 8192, 8192, comm_sms=16)
    short, long = (node.predict(program, comm, clock=c, **args).total_s for c in ("short", "dvfs"))
    assert short < long
    assert node.predict_run(program, comm, 1, **args) == pytest.approx(short)
    assert node.predict_run(program, comm, 50, 3000, **args) == pytest.approx(long, rel=1e-3)


def test_ulysses_run():
    from tilesight.distributed import B200_NVLINK, Ulysses
    u = Ulysses(1, 16384, 128)
    short, long = u.predict_run(B200_NVLINK, 1), u.predict(B200_NVLINK).total_s
    assert short <= long and u.predict_run(B200_NVLINK, 20, 5) <= long * (1 + 1e-9)
