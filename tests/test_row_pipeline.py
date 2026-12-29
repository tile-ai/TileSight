"""CPU-only tests. No archived experiments are needed."""
from dataclasses import replace
import math
import pytest

from tilesight.distributed import (
    H200_NVLINK, B200_NVLINK, Transfer, MulticastService, RowSchedule,
    ScheduleCandidate, shortlist, predict_fused,
)
from tilesight.power import Activity, PowerModel

@pytest.mark.parametrize('ranks,rows,width,tasks,slots,c', [
    (8,4,64,4,72,4), (8,4,64,4,42,64), (4,32,16,8,128,4),
    (8,1,32,7,56,8), (4,6,48,8,70,32), (8,16,16,8,42,64)])
def test_compressed_schedule_equals_slot_replay(ranks,rows,width,tasks,slots,c):
    t = Transfer(B200_NVLINK, 'multicast', 65536*ranks*rows*width, ranks, 7.5e-6, c)
    schedule = RowSchedule(rows, width, tasks, slots, 3)
    waves = math.ceil(rows*tasks*ranks/slots)
    plan = schedule.compile(t, waves)
    for compute in (0., t.link_s*.25, t.link_s, 4*t.link_s):
        ready = [0.]*(rows*tasks)
        for row in range(rows):
            frac = min(1., ((row+1)*width+3*c-1)/(rows*width))
            ready.extend([t.hop_s+frac*t.link_s]*(tasks*(ranks-1)))
        free = [0.]*slots
        for i,release in enumerate(ready):
            free[i%slots] = max(free[i%slots],release)+compute/waves
        assert plan.duration(compute) == pytest.approx(max(free))
        assert max(compute, plan.end_s) <= plan.duration(compute) <= compute+plan.end_s+1e-15

def test_geometry_and_credit():
    b = RowSchedule.from_tiles(shard_rows=1024,reduction=8192,columns=1024,
            comm_m=256,comm_k=128,compute_m=256,compute_n=256,slots=72,chunks=3)
    h = RowSchedule.from_tiles(shard_rows=1024,reduction=8192,columns=1024,
            comm_m=256,comm_k=128,compute_m=128,compute_n=256,slots=128,chunks=3)
    assert b.rows_per_rank == h.rows_per_rank == 4
    assert b.tasks_per_row == 4 and h.tasks_per_row == 8
    srv = MulticastService('b200',8,65536,3,600.,((2,100.),(6,20.),(64,10.)))
    t = Transfer(B200_NVLINK,'multicast',2*8192*8192,8,sms=4)
    s = replace(b,service=srv)
    assert s.communication_s(t) == pytest.approx(t.size/600.e9+4*12*60e-9)
    assert s.communication_s(replace(t,sms=64)) == pytest.approx(t.size/600.e9+4*64*10e-9)
    with pytest.raises(ValueError): s.compile(t,3)
    with pytest.raises(ValueError): s.communication_s(replace(t,ranks=4))
    with pytest.raises(ValueError): s.communication_s(replace(t,profile=H200_NVLINK))
    with pytest.raises(ValueError): s.communication_s(replace(t,sms=1))
    with pytest.raises(ValueError): s.communication_s(replace(t,sms=None))
    with pytest.raises(ValueError): replace(s,chunks=1).communication_s(t)
    with pytest.raises(ValueError): replace(s,slots=0)
    with pytest.raises(ValueError): replace(srv,signal_ns=((4,3.),(2,2.)))
    with pytest.raises(ValueError):
        RowSchedule.from_tiles(shard_rows=1000,reduction=512,columns=1024,
            comm_m=256,comm_k=128,compute_m=128,compute_n=256,slots=64,chunks=3)

def test_joint_activity_uses_calibrated_transfer_once():
    class Body:
        activity = Activity(.0001,1.9e9,120,(('tensor_bf16_flop',1.e11),),gap_s=2e-6)
        def duration_at(self,f): return .0001*1.9e9/f
    link = Transfer(H200_NVLINK,'multicast',65536*8*32*4,8,7.5e-6)
    srv = MulticastService('h200',8,65536,3,320.,((2,90.),(6,50.)))
    sched = RowSchedule(4,32,8,120,3,srv)
    kwargs = dict(waves=3,comm_sms=4,replaces_output=False,model=PowerModel.load('h200_sxm'))
    plain = predict_fused(Body(),link,**kwargs)
    fused = predict_fused(Body(),link,row_schedule=sched,**kwargs)
    plan = sched.compile(replace(link,sms=4),3)
    a = fused.solution.activity
    assert fused.pipeline_s == pytest.approx(plan.duration(fused.compute_s))
    assert a.active_sms == pytest.approx(120+4*plan.end_s/a.duration_s)
    assert a.events == plain.solution.activity.events
    assert a.endpoint_j == link.endpoint_j
    assert fused.total_s == pytest.approx(a.duration_s+2e-6)
    assert predict_fused(Body(),link,row_schedule=None,**kwargs) == plain

def test_shortlist_budget_and_no_repeated_schedules():
    a = ScheduleCandidate(1,(256,128,64),3,4,.2,.15)
    rows = [a,replace(a,index=2),replace(a,index=3,tile=(256,256,64),fused_s=.25,compute_s=.1),
            replace(a,index=4,stages=4,fused_s=.22),replace(a,index=5,comm_sms=2,compute_s=.07,fused_s=.24)]
    assert shortlist(rows,3) == (1,3,4)
    assert shortlist(reversed(rows),5) == (1,3,4,5,2)
    assert shortlist(rows,1) == (1,)
    assert shortlist([a,replace(a,index=2,stages=4)],1) == (2,)
    with pytest.raises(ValueError): shortlist(rows,0)
    with pytest.raises(ValueError): shortlist([a,a],1)
    with pytest.raises(ValueError): replace(a,compute_s=float('nan'))


def test_service_reconstructs_slope_and_count_from_independent_measurements():
    samples = dict(gpu="b200", ranks=4, block_bytes=65536, chunks=3,
                   stream_samples=((64 << 20, 110e-6), (128 << 20, 210e-6)),
                   rows_per_rank=32, blocks_per_row=16,
                   signal_samples={2: 230e-6, 8: 223e-6, 64: 210e-6})
    service = MulticastService.from_timings(**samples)
    assert service.stream_gbs == pytest.approx((64 << 20) / 100e-6 / 1e9)
    assert service.overhead_s(2) == pytest.approx(20e-6 / (32 * 6))
    assert service.overhead_s(8) == pytest.approx(13e-6 / (32 * 16))
    assert service.overhead_s(64) == 0
    for bad in (dict(stream_samples=((64 << 20, 110e-6), (128 << 20, 109e-6))),
                dict(signal_samples={4: 1e-4}), dict(signal_samples={2: float("nan"), 64: 1e-4}),
                dict(rows_per_rank=0), dict(blocks_per_row=1.5), dict(chunks=False)):
        with pytest.raises(ValueError):
            MulticastService.from_timings(**{**samples, **bad})


def test_check_declared_physical_slots_and_transfer_geometry():
    from tilesight.distributed import B200_ROW_MULTICAST_8
    s = RowSchedule.from_tiles(shard_rows=1024, reduction=8192, columns=1024,
                               comm_m=256, comm_k=128, compute_m=256, compute_n=256,
                               slots=72, chunks=3, sm_per_slot=2, element_bytes=2,
                               service=B200_ROW_MULTICAST_8)
    link = Transfer(B200_NVLINK, "multicast", 2 * 8192 * 8192, 8, sms=4)
    assert s.compile(link, 2).waves == 2
    with pytest.raises(ValueError, match="physical SM count"):
        class Body:
            activity = Activity(.0001, 1.8e9, 72, (("tensor_bf16_flop", 1.e11),))
        predict_fused(Body(), link, waves=2, comm_sms=4, replaces_output=False, row_schedule=s)
    with pytest.raises(ValueError, match="persistent slots"):
        replace(s, slots=73).compile(link, 2)
    with pytest.raises(ValueError, match="bytes disagree"):
        replace(s, service=None).communication_s(replace(link, size=link.size * 2))
    with pytest.raises(ValueError):
        replace(s, block_bytes=32768)
    with pytest.raises(ValueError):
        replace(s, sm_per_slot=0)


def test_row_service_calibration_does_not_leak_between_profiles():
    from tilesight.distributed import H200_ROW_MULTICAST_8, B200_ROW_MULTICAST_8
    assert H200_ROW_MULTICAST_8.stream_gbs == pytest.approx(369.543418667)
    assert B200_ROW_MULTICAST_8.stream_gbs == pytest.approx(699.67310015664)
    assert B200_ROW_MULTICAST_8.overhead_s(6) == pytest.approx(328.36720347168e-9)
    assert H200_ROW_MULTICAST_8.overhead_s(6) == pytest.approx(47.2031417285e-9)
    assert B200_ROW_MULTICAST_8.overhead_s(12) == pytest.approx(
        .5 * (B200_ROW_MULTICAST_8.overhead_s(8) + B200_ROW_MULTICAST_8.overhead_s(16)))
    with pytest.raises(ValueError):
        B200_ROW_MULTICAST_8.overhead_s(65)


def test_b200_projection_reuses_coefficients_but_counts_four_rank_signals():
    from tilesight.distributed import B200_ROW_MULTICAST_4_FROM_8, B200_ROW_MULTICAST_8

    s8 = B200_ROW_MULTICAST_8
    s4 = B200_ROW_MULTICAST_4_FROM_8
    assert s8.ranks == 8 and s4 == replace(s8, ranks=4)
    assert [c for c, _ in s8.signal_ns] == [2, 4, 6, 8, 16, 64]
    size = 128 << 20
    t8 = Transfer(B200_NVLINK, "multicast", size, 8, sms=6)
    t4 = replace(t8, ranks=4)
    rows8 = RowSchedule(16, 16, 4, 64, 3, s8, sm_per_slot=2, block_bytes=65536)
    rows4 = replace(rows8, rows_per_rank=32, service=s4)
    stream = size / (s8.stream_gbs * 1e9)
    assert rows8.communication_s(t8) == pytest.approx(stream + 16 * 16 * s8.overhead_s(6))
    assert rows4.communication_s(t4) == pytest.approx(stream + 32 * 16 * s8.overhead_s(6))
    with pytest.raises(ValueError, match="calibration"):
        replace(rows4, service=s8).communication_s(t4)
