"""FlashAttention times. fa3: flash_attn 2e53092, BF16, non-causal (H200). fa4: flash_attn.cute eaf806d, BF16, causal (B200).

    python run_flash_attention.py fa3 --run short     --out fa3_short.csv
    python run_flash_attention.py fa4 --run sustained --out fa4_sustained.csv

short      5 repeats of: idle for 1 s, then 5 warm-up and 10 timed launches without a cache flush. Median over the repeats.
flushed    a 512 MB memset before every launch, CUDA events around the launch, median of at least 50 launches.
sustained  a CUDA graph of launches, replayed for at least 1 s after a warm-up. FA4 cycles through up to 16 sets of inputs (4x the L2), FA3 reuses one set.

The shapes come from ../data/single_launch/<kernel>_*.csv, or from --shapes with columns batch, heads, kv_heads, seq_len, head_dim.
The first output of every shape is compared with PyTorch.
"""
import argparse, csv, ctypes, statistics as st, threading, time
from pathlib import Path

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("kernel", choices=["fa3", "fa4"]); ap.add_argument("--run", choices=["short", "flushed", "sustained"], required=True)
ap.add_argument("--out", required=True); ap.add_argument("--shapes"); ap.add_argument("--limit", type=int)
a = ap.parse_args()
import torch  # noqa: E402
from make_tables import l2_section  # noqa: E402

if a.kernel == "fa3":
    from flash_attn_interface import flash_attn_func
else:
    from flash_attn.cute import flash_attn_func
CAUSAL = a.kernel == "fa4"
COLS = ["batch", "heads", "kv_heads", "seq_len", "head_dim"]
WARM, TIMED, REPEATS = 5, 10, 5


def first(x):
    return x[0] if isinstance(x, (tuple, list)) else x


def launch(x):
    return first(flash_attn_func(*x, causal=CAUSAL))


def event():
    return torch.cuda.Event(enable_timing=True)


def check(x, h, kv):
    out = launch(x)
    b, s = x[0].shape[:2]
    if b * h * s * s > 2 ** 34:                     # PyTorch would run out of memory
        return
    q, k, v = (t.transpose(1, 2) for t in x)
    k, v = (t.repeat_interleave(h // kv, 1) for t in (k, v))
    ref = torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=CAUSAL).transpose(1, 2)
    err = (out.float() - ref.float()).abs().max().item()
    assert err < 0.05, "wrong result, error %g" % err


# A host callback holds the stream until all 15 launches are in the queue. Without it, a kernel shorter than the host launch time is
# measured as the host launch time.
gate, passed = threading.Event(), []
hold = ctypes.CFUNCTYPE(None, ctypes.c_void_p)(lambda _: passed.append(gate.wait(2)))


def short(x, _):
    cuda = ctypes.CDLL("libcuda.so.1"); cuda.cuLaunchHostFunc.argtypes = [ctypes.c_void_p] * 3
    for _ in range(5):
        launch(x)
    torch.cuda.synchronize()
    res = []
    for _ in range(REPEATS):
        ev = [(event(), event()) for _ in range(WARM + TIMED)]
        time.sleep(1.0); gate.clear(); passed.clear()
        assert cuda.cuLaunchHostFunc(torch.cuda.current_stream().cuda_stream, ctypes.cast(hold, ctypes.c_void_p), None) == 0
        for s, e in ev:
            s.record(); launch(x); e.record()
        gate.set(); torch.cuda.synchronize()
        assert passed == [True]
        res.append(st.mean(s.elapsed_time(e) for s, e in ev[WARM:]) * 1e3)
    return st.median(res)


def flushed(x, _):
    buf = torch.empty(2 ** 27, dtype=torch.int32, device="cuda")
    for _ in range(5):
        launch(x)
    res, t0 = [], time.time()
    while len(res) < 50 or time.time() - t0 < 0.5:
        s, e = event(), event()
        buf.zero_(); s.record(); launch(x); e.record(); e.synchronize()
        res.append(s.elapsed_time(e) * 1e3)
    return st.median(res)


def sustained(x, new):
    sets = [x]
    if a.kernel == "fa4":
        l2, size = 126.5 * 2 ** 20, sum(t.numel() * 2 for t in x)
        sets += [new() for _ in range(max(2, min(16, int(-(-4 * l2 // size)))) - 1)]
    for y in sets:
        launch(y)
    torch.cuda.synchronize()
    s, e = event(), event()
    s.record(); launch(x); e.record(); e.synchronize()
    n = max(len(sets), int(3.0 / max(s.elapsed_time(e), 1e-3))); n -= n % len(sets)             # about 3 ms per replay
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        for y in sets:
            launch(y)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for i in range(n):
            launch(sets[i % len(sets)])
    t0 = time.time()
    while time.time() - t0 < 0.3:
        graph.replay(); torch.cuda.synchronize()
    res, t0 = [], time.time()
    while time.time() - t0 < 1.0:
        s, e = event(), event()
        s.record(); graph.replay(); e.record(); e.synchronize()
        res.append(s.elapsed_time(e) * 1e3 / n)
    return st.median(res)


src = a.shapes or Path(__file__).resolve().parents[1] / "data/single_launch" / {"fa3": "fa3_h200.csv", "fa4": "fa4_b200.csv"}[a.kernel]
with open(a.out, "w", newline="") as f:
    w = csv.writer(f, lineterminator="\n"); w.writerow(["shape_id", *COLS, "causal", *(["l2_section"] if CAUSAL else []), "measured_us", "run"])
    for r in list(csv.DictReader(open(src)))[:a.limit]:
        b, h, kv, s, d = (int(r[c]) for c in COLS)
        torch.manual_seed(0)
        new = lambda: tuple(torch.randn(b, s, n, d, device="cuda", dtype=torch.bfloat16) for n in (h, kv, kv))
        x = new()
        check(x, h, kv)
        us = {"short": short, "flushed": flushed, "sustained": sustained}[a.run](x, new)
        name = "b%d_h%d%s_s%d_d%d" % (b, h, "" if kv == h else "_kv%d" % kv, s, d)
        w.writerow([name, b, h, kv, s, d, int(CAUSAL), *([l2_section(s, d)] if CAUSAL else []), us, a.run]); f.flush()
        print(name, "%.2f us" % us, flush=True)
        del x; torch.cuda.empty_cache()
