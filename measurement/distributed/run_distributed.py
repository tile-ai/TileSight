"""Collectives and fused kernels on 8 GPUs (Figs. 7 and 8), BF16. Build first with build_distributed.py.

    torchrun --standalone --nproc_per_node=8 run_distributed.py H200 --run short     --out short.csv
    torchrun --standalone --nproc_per_node=8 run_distributed.py H200 --run sustained --out sustained.csv

short      3 rounds of 5 warm-up and 20 timed iterations. The L2 is flushed before the timed iterations of Ulysses only, as ThunderKittens does.
sustained  about 4 s of iterations without a flush.
The cases come from ../../data/sustained/distributed.csv, --op and --case select some of them. Ulysses needs flash_attn.cute (FlashAttention-4).
Times are the mean over the ranks, and the median over the rounds.
"""
import argparse, csv, math, os, statistics as st, sys, time
from pathlib import Path

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("gpu", choices=["H200", "B200"]); ap.add_argument("--run", choices=["short", "sustained"], required=True); ap.add_argument("--out", required=True)
ap.add_argument("--op", nargs="+"); ap.add_argument("--case", nargs="+")
a = ap.parse_args()
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "build"))
import torch  # noqa: E402
import torch.distributed as dist  # noqa: E402
import _C  # noqa: E402

RANK, P = int(os.environ["LOCAL_RANK"]), int(os.environ["WORLD_SIZE"])
assert P == 8
torch.cuda.set_device(RANK)
dist.init_process_group("nccl", device_id=torch.device("cuda", RANK))
torch.manual_seed(RANK)


def tensor(shape, multicast=False, dtype=torch.bfloat16):
    t = _C.TKParallelTensor(shape, dtype=dtype, local_rank=RANK, local_world_size=P, multicast=multicast)
    t.data_.zero_()
    return t


def randn(*shape, scale=1.0):
    return torch.randn(shape, dtype=torch.bfloat16, device="cuda") * scale


def sync():
    torch.cuda.synchronize(); dist.barrier()


def make(r):
    """the launch function of a case, and the function that restores its input"""
    n, m, k, c, b, s, h, d = (int(r[x]) for x in ("N", "M", "K", "comm_sms", "B", "seq_len", "H", "D"))
    op, restore = r["op"], lambda: None
    bar = tensor((2, 1024, 1024) if op == "ag_gemm" else (1, 1), True, torch.int)
    if op == "all_gather":
        x, y = tensor((n, n // P)), tensor((n, n), True)
        x.data_.normal_()
        f = _C.all_gather_tail if n % 1024 else _C.all_gather
        return lambda: f(y, x, bar), restore
    if op == "reduce_scatter":
        x, y = tensor((n, n), True), tensor((n, n // P))
        x.data_.normal_()
        f = _C.reduce_scatter_tail if n % 2048 else _C.reduce_scatter
        return lambda: f(y, x, bar), restore
    if op == "all_reduce":                                              # in place: the input is restored before it overflows BF16
        x, x0 = tensor((n, n), True), randn(n, n)
        restore = lambda: x.data_.copy_(x0)
        restore()
        return lambda: _C.all_reduce(x, bar), restore
    if op == "all_to_all":
        x, y = tensor((b, s // P, h, d)), tensor((b, s, h // P, d))
        x.data_.normal_()
        return lambda: _C.all_to_all(y, x, bar, 2, 1), restore
    if op in ("ag_gemm", "gemm_rs"):
        q = k ** -0.25
        w = randn(*((n, k) if a.gpu == "B200" else (k, n)), scale=q)    # the B200 kernels take B transposed
        if op == "ag_gemm":
            x, y = tensor((m, k), True), torch.zeros((m, n), dtype=torch.bfloat16, device="cuda")
            x.data_[RANK * (m // P):(RANK + 1) * (m // P)].normal_().mul_(q)
            return lambda: _C.ag_gemm(x, w, y, bar, c), restore
        x, y = randn(m, k, scale=q), tensor((m // P, n))
        return lambda: _C.gemm_rs(x, w, y, bar), lambda: y.data_.zero_()
    from flash_attn.cute.interface import _flash_attn_fwd                # ulysses_attn: 3 all-to-all, attention, 1 all-to-all
    seq, heads = [tensor((b, s // P, h, d)) for _ in range(4)], [tensor((b, s, h // P, d)) for _ in range(4)]
    for t in seq[:3]:
        t.data_.normal_()
    lse = torch.zeros((b, h // P, s), device="cuda", dtype=torch.float32)
    back = _C.offset if r["variant"] == "offset" else _C.ulysses_a2a

    def run():
        for i in range(3):
            _C.ulysses_a2a(heads[i], seq[i], bar, 2, 1)
        _flash_attn_fwd(*(t.data_ for t in heads[:3]), softmax_scale=d ** -0.5, causal=True, out=heads[3].data_, lse=lse)
        back(seq[3], heads[3], bar, 1, 2)
    return run, restore


def event():
    return torch.cuda.Event(enable_timing=True)


def short(fn, flush):
    for _ in range(5):
        fn()
    torch.cuda.synchronize()
    if flush:
        buf, ev = torch.empty(2 ** 26, dtype=torch.bfloat16, device="cuda"), [(event(), event()) for _ in range(20)]
        for s, e in ev:
            buf.random_(0, 100); s.record(); fn(); e.record()
        torch.cuda.synchronize()
        return st.mean(s.elapsed_time(e) for s, e in ev)
    s, e = event(), event()
    s.record()
    for _ in range(20):
        fn()
    e.record(); torch.cuda.synchronize()
    return s.elapsed_time(e) / 20


def sustained(fn, restore, ms):
    iters = 20 * max(4, math.ceil(4100 / max(ms, 0.01) / 20))
    ev = [(event(), event()) for _ in range(iters // 20)]
    for s, e in ev:
        restore(); s.record()
        for _ in range(20):
            fn()
        e.record()
    torch.cuda.synchronize()
    return st.mean(s.elapsed_time(e) for s, e in ev) / 20


rows = [r for r in csv.DictReader(open(HERE.parents[1] / "data/sustained/distributed.csv")) if r["gpu"] == a.gpu and (not a.op or r["op"] in a.op) and (not a.case or r["case_id"] in a.case)]
if RANK == 0:
    f = open(a.out, "w", newline=""); w = csv.writer(f, lineterminator="\n")
    w.writerow(["gpu", "op", "case_id", "variant", "N", "M", "K", "comm_sms", "B", "seq_len", "H", "D", "measured_ms" if a.run == "short" else "sustained_ms"])
for r in rows:
    fn, restore = make(r)
    sync(); fn(); sync()
    times = []
    for _ in range(3 if a.run == "short" else 1):
        restore(); sync(); time.sleep(0.25)
        ms = torch.tensor(short(fn, a.run == "short" and r["op"] == "ulysses_attn"), device="cuda", dtype=torch.float64)
        if a.run == "sustained":
            dist.broadcast(ms, 0); restore(); sync()
            ms.fill_(sustained(fn, restore if r["op"] == "all_reduce" else lambda: None, ms.item()))
        dist.all_reduce(ms); times.append(ms.item() / P)
    if RANK == 0:
        w.writerow([r[x] for x in ("gpu", "op", "case_id", "variant", "N", "M", "K", "comm_sms", "B", "seq_len", "H", "D")] + [st.median(times)]); f.flush()
        print(r["case_id"], r["variant"], "%.4f ms" % st.median(times), flush=True)
    del fn, restore; torch.cuda.empty_cache()
dist.destroy_process_group()
