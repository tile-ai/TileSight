"""Interconnect microbenchmarks on ThunderKittens tensors. Build first with build.sh.

    torchrun --standalone --nproc_per_node=2 run_interconnect.py link      --out link.jsonl         store and add bandwidth, paced local / remote pairs
    torchrun --standalone --nproc_per_node=2 run_interconnect.py multicast --out multicast.jsonl    multicast bandwidth and endpoint energy
    torchrun --standalone --nproc_per_node=8 run_interconnect.py nvls      --out nvls.jsonl         reduction, multicast, and two mixes of both
    python fit_interconnect.py --gpu H200 link.jsonl multicast.jsonl nvls.jsonl                     the constants of the model

Use idle GPUs on one NVSwitch. Rank 0 writes one line per rank and run. Board power is the slope of the NVML energy counter over the last 70% of a run.
"""
import argparse, json, os, sys, threading, time
from pathlib import Path

import torch
import torch.distributed as dist

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("probe", choices=["link", "multicast", "nvls"]); ap.add_argument("--out", required=True)
a = ap.parse_args()
sys.path.insert(0, str(Path(__file__).resolve().parent / "build" / a.probe))
import _C  # noqa: E402
import pynvml as nv  # noqa: E402

RANK, P = int(os.environ["LOCAL_RANK"]), int(os.environ["WORLD_SIZE"])
assert P == (8 if a.probe == "nvls" else 2), "wrong number of ranks"
torch.cuda.set_device(RANK)
dist.init_process_group("nccl", device_id=torch.device("cuda", RANK))
nv.nvmlInit()
UUID = str(torch.cuda.get_device_properties(RANK).uuid)
HANDLE = nv.nvmlDeviceGetHandleByUUID(UUID if UUID.startswith("GPU-") else "GPU-" + UUID)
NAME = torch.cuda.get_device_name()


def tensor(shape, multicast, dtype=torch.bfloat16):
    t = _C.TKParallelTensor(shape, dtype=dtype, local_rank=RANK, local_world_size=P, multicast=multicast)
    t.data_.zero_()
    return t


def sync():
    torch.cuda.synchronize(); dist.barrier()


def timed(fn, iters):
    e0, e1 = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    e0.record()
    for _ in range(iters):
        fn()
    e1.record(); torch.cuda.synchronize()
    return e0.elapsed_time(e1) * 1e-3


def write(**r):
    rows = [None] * P
    dist.all_gather_object(rows, dict(r, probe=a.probe, gpu=NAME, rank=RANK))
    if RANK == 0:
        with open(a.out, "a") as f:
            f.writelines(json.dumps(x) + "\n" for x in rows)
        print(json.dumps(rows[0]), flush=True)


def nvlink_bytes(mode=None):
    """NVML cumulative payload on this GPU. Use the same fields for both reads."""
    modes = [(tx, rx, scale, scopes) for tx, rx, scale in [(138, 139, 1024), (202, 204, 1)]
             for scopes in [[0xffffffff], list(range(18))]]
    for tx, rx, scale, scopes in ([mode] if mode else modes):
        try:
            values = [nv.nvmlDeviceGetFieldValues(HANDLE, [(field, s) for s in scopes])
                      for field in (tx, rx)]
            if any(x.nvmlReturn != 0 for v in values for x in v):
                continue
            return (tx, rx, scale, scopes), [sum(int(x.value.ullVal) for x in v)*scale for v in values]
        except nv.NVMLError:
            continue
    return None, None


def measure(fn, size, **info):
    """about 2.5 s of launches, with the energy counter sampled every 20 ms"""
    for _ in range(6):
        fn()
    sync()
    n = torch.tensor([timed(fn, 32) / 32], device="cuda"); dist.broadcast(n, 0)
    iters, samples, stop = max(50, min(42000, int(2.5 / n.item()))), [], threading.Event()

    multicast_row = info['kind'] == 'multicast'

    def sample():
        while not stop.wait(0.02):
            tick = time.time()
            joules = nv.nvmlDeviceGetTotalEnergyConsumption(HANDLE) * 1e-3
            if multicast_row:
                samples.append((tick, joules, nv.nvmlDeviceGetClockInfo(HANDLE, nv.NVML_CLOCK_SM),
                                nv.nvmlDeviceGetTemperature(HANDLE, nv.NVML_TEMPERATURE_GPU),
                                nv.nvmlDeviceGetCurrentClocksEventReasons(HANDLE)))
            else:
                samples.append((tick, joules))
    sync(); time.sleep(0.15)
    if multicast_row:
        mode, start = nvlink_bytes()
    dist.barrier()
    th = threading.Thread(target=sample); th.start(); t0 = time.time()
    s = timed(fn, iters)
    t1 = time.time()
    stop.set(); th.join(); dist.barrier()
    w = [x for x in samples if t0 + 0.3 * s < x[0] < t0 + s - 0.02]
    if multicast_row:
        time.sleep(0.16)
        end = nvlink_bytes(mode)[1] if mode else None
        ratio = [(b-a)/(size*iters) for a,b in zip(start,end)] if end else (None,None)
        mean = lambda i: sum(x[i] for x in w)/len(w) if w else None
        info.update(world=P, mhz=mean(2), temp=mean(3), samples=len(w), host_diff=t1-t0-s,
                    cap=sum(bool(x[4]&4) for x in w)/len(w) if w else None, tx=ratio[0], rx=ratio[1])
        if len(w)<2:
            write(**info, bytes=size, iters=iters, seconds=s, gbps=size*iters/s*1e-9, watts=None)
            return
    write(**info, bytes=size, iters=iters, seconds=s, gbps=size * iters / s * 1e-9, watts=(w[-1][1] - w[0][1]) / (w[-1][0] - w[0][0]))


def link():
    m = n = 16384
    c, bar, size = tensor((m, n), False), tensor((1, 1), True, torch.int), m * n * 2
    sms_all = torch.cuda.get_device_properties(RANK).multi_processor_count
    plan = [(16, 120), (32, 240), (64, 360), (64, 480)] if "B200" in NAME else [(16, 70), (32, 140), (64, 210), (64, 265)]       # SMs, GB/s
    for rep in range(2):
        for sms, rate in plan[::-1] if rep else plan:
            interval = round(16384 * sms * 4 / rate)
            for add in (True, False) if rep else (False, True):
                for local in (0, 1) if rep else (1, 0):
                    measure(lambda: _C.link_probe(c, bar, add, sms, 4, local, interval), size, kind="add" if add else "store", sms=sms, rate=rate, local=local, rep=rep)
    for add in (False, True):
        measure(lambda: _C.link_probe(c, bar, add, sms_all, 4, 0, 0), size, kind="add" if add else "store", sms=sms_all, rate=0, local=0, rep=0)


def multicast():
    k = 8192
    for m in (16384, 32768):
        x, bar = tensor((m, k), True), tensor((2, 1024, 1024), True, torch.int)
        x.data_.normal_().div_(k ** 0.25)
        b, c = (torch.zeros(s, device="cuda", dtype=torch.bfloat16) for s in (((256, k) if "B200" in NAME else (k, 256)), (m, 256)))
        for sms in (4, 8, 16, 32, 64) if m == 16384 else (64, 32, 16, 8, 4):
            measure(lambda: _C.all_gather_matmul(x, b, c, bar, sms), m * k * 2, kind="multicast", sms=sms, rate=0, local=0, rep=0)


def nvls():
    n = 65536                                                       # 8 GiB per load
    x, y, bar = tensor((n, n), True), tensor((n, n), True), tensor((1, 1), True, torch.int)
    loads = [(8, 0, 0, 8), (0, 8, 1, 8), (2, 6, 2, 2), (6, 2, 2, 6)]       # GiB reduced, GiB multicast, kind, k
    for rep in range(3):
        for reduce_gib, multicast_gib, kind, k in loads[rep:] + loads[:rep]:
            fn = lambda: _C.nvls(x, y, bar, kind, k)
            for _ in range(5):
                fn()
            sync(); time.sleep(0.2); dist.barrier()
            write(kind="nvls", reduce_gib=reduce_gib, multicast_gib=multicast_gib, rep=rep, time_us=timed(fn, 20) / 20 * 1e6)


if os.path.exists(a.out) and RANK == 0:
    os.remove(a.out)
sync()
{"link": link, "multicast": multicast, "nvls": nvls}[a.probe]()
dist.destroy_process_group()
