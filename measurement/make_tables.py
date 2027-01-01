"""Build the tables of data/. CPU only.

    python make_tables.py cases OUT_DIR                            the cases of every table, without times: input of the measurement scripts
    python make_tables.py check                                    compare these cases with the tables in data/
    python make_tables.py merge TABLE OUT_DIR RUN.csv [RUN.csv ..]  outputs of the measurement scripts -> tables in the format of data/

TABLE and its RUN files:
    gemm          short and sustained output of run_gemm.py, for any number of GPUs
    fa3, fa4      short, flushed, and sustained output of run_flash_attention.py
    distributed   short and sustained output of distributed/run_distributed.py
    pruning       TK and TD output of pruning/run_pruning.py
    l2_hit_rate   output of l2_hit_rate/run_l2_hit_rate.py
    vllm          output of vllm/run_vllm.py
The kernel columns of the GEMM table (tile, stages, cluster, order) come from run_gemm.py --search. All others follow from the rules below.
"""
import csv, sys
from itertools import product
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "data"


# ------------------------------------------------------------------ cases
def gemm():
    """C[M,N] = A[M,K] B[K,N]: the (N, K) of the projection and MLP layers of LLMs and some squares, over a sweep of M"""
    nk = [(1024, 7168), (1024, 8192), (2048, 2048), (3584, 8192), (4096, 4096), (6144, 6144), (7168, 19200), (8192, 3584), (8192, 8192), (8192, 28672), (11008, 4096), (12288, 12288),
          (12288, 49152), (14336, 4096), (14336, 14336), (14336, 57344), (16384, 16384), (19200, 7168), (28672, 4096), (28672, 8192), (49152, 12288), (57344, 14336)]
    cases = [(m, n, k) for n, k in nk for m in (1, 4, 16, 64, 256, 1024, 2048, 4096, 8192, 16384)]
    cases += [(128, 8192, 8192), (1024, 7168, 7168), (4096, 7168, 7168), (4096, 4096, 14336), (4096, 4096, 16384)]
    return [dict(shape_id="M%d_N%d_K%d" % c, M=c[0], N=c[1], K=c[2]) for c in cases]


def l2_section(seq, dim):
    """heads that FlashAttention-4 schedules together: the largest power of two whose K and V fit in 50 MiB"""
    n = 50 * 2 ** 20 // (seq * 2 * dim * 2)
    return 2 ** (n.bit_length() - 1) if n else 1


PAPER_FA = [(1, 32, 32, 1024, 64), (1, 32, 32, 2048, 64), (1, 32, 32, 4096, 64), (2, 32, 32, 2048, 64), (4, 32, 32, 2048, 64), (1, 32, 32, 2048, 128), (1, 32, 32, 8192, 128), (4, 32, 32, 2048, 128),
            (1, 64, 64, 4096, 128), (1, 32, 32, 4096, 128), (2, 32, 32, 2048, 128), (1, 64, 64, 2048, 128), (1, 32, 8, 2048, 64), (1, 32, 8, 4096, 64), (1, 32, 16, 2048, 64), (1, 32, 8, 2048, 128),
            (1, 32, 8, 4096, 128), (1, 32, 16, 2048, 128), (1, 64, 8, 4096, 128), (1, 64, 16, 4096, 128), (2, 32, 8, 2048, 128), (2, 32, 16, 2048, 128), (4, 32, 8, 2048, 128), (1, 32, 16, 4096, 128)]


def attention(kernel):
    """(batch, heads, kv_heads, seq_len, head_dim): the 24 shapes of the paper, and the attention layers of common LLMs over batch size and length"""
    layers = [(12, 12, 64), (16, 2, 128), (16, 16, 64), (20, 20, 64), (24, 8, 128), (25, 25, 64), (28, 4, 128), (32, 8, 64), (40, 8, 128), (64, 8, 128)]
    cases = PAPER_FA + [(b, h, kv, s, d) for h, kv, d in layers for b, lengths in ((1, (1024, 2048, 4096, 8192, 16384)), (4, (1024, 2048, 4096, 8192))) for s in lengths]
    cases += [(b, 32, kv, s, 128) for kv, b, lengths in ((8, 1, (512, 1024, 8192, 16384)), (8, 2, (512, 1024)), (8, 4, (512, 1024, 4096, 8192)),
                                                       (32, 1, (512, 1024, 16384)), (32, 2, (512, 1024, 4096, 8192)), (32, 4, (512, 1024, 4096, 8192))) for s in lengths]
    rows = []
    for b, h, kv, s, d in dict.fromkeys(cases):
        r = dict(shape_id="b%d_h%d%s_s%d_d%d" % (b, h, "" if kv == h else "_kv%d" % kv, s, d), batch=b, heads=h, kv_heads=kv, seq_len=s, head_dim=d, causal=int(kernel == "fa4"))
        rows.append(dict(r, l2_section=l2_section(s, d), in_paper=int((b, h, kv, s, d) in PAPER_FA)) if kernel == "fa4" else r)
    return rows


def l2_hit_rate():
    """30 shapes x 13 tiles x 3 values of group_m, on four GPUs"""
    nk = {512: [(1024, 7168), (1024, 8192), (7168, 19200), (8192, 28672), (12288, 12288), (12288, 49152), (14336, 14336), (14336, 57344), (19200, 7168), (28672, 8192), (49152, 12288), (57344, 14336)],
          2048: [(12288, 12288), (12288, 49152), (49152, 12288)],
          4096: [(1024, 7168), (1024, 8192), (7168, 19200), (8192, 28672), (14336, 14336), (14336, 57344), (19200, 7168), (28672, 8192), (57344, 14336)],
          8192: [(1024, 8192), (8192, 28672), (28672, 8192)], 16384: [(1024, 7168), (7168, 19200), (19200, 7168)]}
    tiles = [(32, 64, 32), (32, 128, 32), (64, 32, 32), (64, 64, 32), (64, 128, 32), (64, 256, 32), (128, 32, 32), (128, 64, 32), (128, 128, 32), (128, 128, 64), (128, 256, 32), (128, 256, 64), (256, 128, 32)]
    return [dict(gpu=g, M=m, N=n, K=k, tile_m=t[0], tile_n=t[1], tile_k=t[2], group_m=x) for g in ("A100", "H200", "B200", "B6000") for m in nk for n, k in nk[m] for t in tiles for x in (1, 4, 8)]


def distributed():
    """collectives over the tensor size N x N, fused GEMMs of LLM layers, and Ulysses attention, on 8 GPUs"""
    sizes = [1024, 1536, 2048, 3072, 4096, 5120, 6144, 7168, 8192, 10240, 12288, 14336, 16384, 20480, 24576, 28672, 32768, 40960, 49152, 65536]
    attn = [(1, s, 128) for s in (4096, 8192, 16384, 32768, 65536)] + [(2, s, 128) for s in (4096, 8192, 16384, 32768)] + [(4, s, 128) for s in (2048, 4096, 8192)] + [(8, 2048, 128), (8, 4096, 128)]
    attn += [(1, 4096, 256), (1, 8192, 256), (1, 16384, 256), (1, 32768, 256), (2, 8192, 256), (4, 4096, 256)]
    ag = [(4096, 4096, {2048: 8, 8192: 16, 32768: 32}), (4096, 1792, {2048: 8, 8192: 16, 32768: 32}), (4096, 14336, {2048: 16, 8192: 24, 16384: 32}),              # K, N, {M: comm_sms}
          (5120, 5120, {2048: 8, 8192: 16, 32768: 32}), (5120, 1792, {2048: 8, 8192: 16}), (5120, 13824, {2048: 16, 8192: 24}),
          (8192, 8192, {2048: 8, 8192: 16, 32768: 32}), (8192, 3584, {2048: 8, 8192: 16}), (8192, 28672, {2048: 24, 8192: 40}),
          (7168, 7168, {2048: 8, 8192: 16, 32768: 32}), (7168, 2048, {2048: 8, 8192: 16})]
    three, two = (2048, 8192, 32768), (2048, 8192)
    rs = [(512, 4096, three), (1792, 4096, three), (14336, 4096, two), (640, 5120, three), (1792, 5120, two), (13824, 5120, two),                                # K, N, M
          (1024, 8192, three), (3584, 8192, two), (28672, 8192, (2048, 4096)), (896, 7168, three), (2048, 7168, three)]
    rows = []

    def add(op, case_id, variant="default", **x):
        rows.append(dict(dict(gpu=gpu, op=op, case_id=("h200_" if gpu == "H200" else "") + case_id, variant=variant), **{c: x.get(c, 0) for c in ("N", "M", "K", "comm_sms", "B", "seq_len", "H", "D")}))

    for gpu in ("H200", "B200"):
        for op in ("all_reduce", "all_gather", "reduce_scatter"):
            for n in sizes:
                if op != "reduce_scatter" or n >= 4096:
                    add(op, "%s_%d" % (op, n), N=n)
        for op, name, variant in (("all_to_all", "all_to_all", "default"), ("ulysses_attn", "ulysses", "default"), ("ulysses_attn", "ulysses", "offset")):
            for i, (b, s, h) in enumerate(attn, 1):
                add(op, "v3_%s_%02d_b%d_s%d_h%d" % (name, i, b, s, h), variant, B=b, seq_len=s, H=h, D=128)
        for i, (k, n, m, c) in enumerate(((k, n, m, c) for k, n, ms in ag for m, c in ms.items()), 1):
            add("ag_gemm", "v3_ag_gemm_%02d_m%d_k%d_n%d_c%d" % (i, m, k, n, c), M=m, K=k, N=n, comm_sms=c)
        for i, (k, n, m) in enumerate(((k, n, m) for k, n, ms in rs for m in ms), 1):
            add("gemm_rs", "v3_gemm_rs_%02d_m%d_k%d_n%d" % (i, m, k, n), M=m, K=k, N=n)
    return rows


def pruning():
    """the test set: every valid configuration of AG+GEMM, for 24 shapes on 8 GPUs and 12 shapes on 4 GPUs"""
    kn = [(4096, 768), (4096, 3584), (8192, 1280), (8192, 7168), (5120, 896), (5120, 3456)]
    shapes = [(m, k, n) for k, n in kn for m in (2048, 6144, 16384)] + [(m, k, n) for m0, k, n in ((4096, 2048, 384), (4096, 2048, 2048), (4096, 7168, 4608)) for m in (m0, 3 * m0)]
    rows = []
    for gpu, (framework, ranks) in product(("B200", "H200"), (("NCCL", 8), ("TD", 8), ("TK", 8), ("TK", 4))):
        for i, (m, k, n) in enumerate(shapes, 1):
            if ranks == 4:                                  # same work per GPU: N doubles
                if i not in (1, 2, 6, 7, 8, 10, 11, 14, 16, 19, 22, 23):
                    continue
                n *= 2
            if framework == "TK":                           # tile_m is fixed in the kernel
                tm = 256 if gpu == "B200" else 128
                groups = (12,) if ranks == 4 or m == 2048 else (1, 12)
                space = [(tm, tn, 64, s, g, c) for g, s, tn, c in product(groups, (3, 4, 5) if gpu == "B200" else (2, 3, 4), (256, 128), (2, 4, 6, 8, 12, 16, 24, 32, 48, 64))]
            else:                                           # (128, 256) with 4 stages does not fit in the shared memory
                space = [(tm, tn, 64, s, g, 0) for g, tm, tn, s in product((1, 4, 12), (64, 128), (128, 256), (3, 4)) if (tm, tn, s) != (128, 256, 4)]
            space = [c for c in space if n % c[1] == 0]
            rows += [dict(zip(("set", "gpu", "framework", "ranks", "shape", "index", "M", "K", "N", "tile_m", "tile_n", "tile_k", "stages", "group_m", "comm_sms"),
                              ("test", gpu, framework, ranks, "P%02d" % i, j, m, k, n, *c))) for j, c in enumerate(space)]
    return rows


def vllm():
    """one run per batch size, in powers of two up to the largest one that we ran"""
    runs = [("nvidia_157", m, x, moe, tp, lo, hi) for m, x, moe, tp, lo, hi in (
        ("a100x1", "qwen2_5_7b", 0, 1, 1, 512), ("a100x1", "qwen2_5_14b", 0, 1, 1, 128), ("a100x1", "qwen3_32b", 0, 1, 1, 16), ("b6000x2", "qwen3_32b", 0, 2, 1, 128), ("b6000x2", "llama33_70b_gguf", 0, 2, 1, 64),
        ("b200x8", "llama33_70b", 0, 8, 1, 2048), ("b200x8", "llama31_405b", 0, 8, 1, 512), ("b200x32", "deepseek_v3", 1, 16, 2, 1024), ("b200x8", "deepseek_v3", 1, 8, 1, 512),
        ("b200x8", "qwen3_coder_480b", 1, 8, 1, 512), ("h200x4_nvl", "llama33_70b", 0, 4, 1, 512), ("h200x4_nvl", "qwen25_72b", 0, 4, 1, 512), ("h200x4_nvl", "qwen3_32b", 0, 4, 1, 512),
        ("h200x8_nvl", "llama33_70b", 0, 8, 1, 512), ("h200x8_nvl", "llama31_405b", 0, 8, 1, 128), ("h200x8_nvl", "deepseek_r1_0528", 1, 8, 1, 256), ("h200x8_nvl", "qwen3_235b_2507", 1, 8, 1, 512))]
    runs += [("mi325_61", m, x, moe, tp, 1, hi) for m, x, moe, tp, hi in (("mi325x8", "llama31_405b", 0, 8, 1024), ("mi325x8", "llama33_70b", 0, 8, 1024), ("mi325x8", "qwen3_235b_2507", 1, 8, 1024),
                                                                       ("mi325x4", "llama31_405b", 0, 4, 128), ("mi325x4", "llama33_70b", 0, 4, 512), ("mi325x4", "qwen3_235b_2507", 1, 4, 512))]
    runs += [("qwen235_b200_10", "b200x8", "qwen3_235b_2507", 1, 8, 1, 512)]
    return [dict(cohort=c, machine=m, model=x, moe=moe, tp=tp, pp=1, batch=2 ** i) for c, m, x, moe, tp, lo, hi in runs for i in range(12) if lo <= 2 ** i <= hi]


CASES = {"gemm": gemm, "fa3": lambda: attention("fa3"), "fa4": lambda: attention("fa4"), "l2_hit_rate": l2_hit_rate, "distributed": distributed, "pruning": pruning, "vllm": vllm}
TABLES = {"gemm": ["single_launch/gemm.csv"], "fa3": ["single_launch/fa3_h200.csv", "single_launch/fa3_h200_short.csv", "sustained/fa3_h200.csv"],
          "fa4": ["single_launch/fa4_b200.csv", "single_launch/fa4_b200_short.csv", "sustained/fa4_b200.csv"], "l2_hit_rate": ["hardware_counters/l2_hit_rate.csv"],
          "distributed": ["sustained/distributed.csv"], "pruning": ["sustained/pruning.csv"], "vllm": ["sustained/vllm.csv"]}


# ------------------------------------------------------------------ files
def read(path):
    return list(csv.DictReader(open(path)))


def write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]), lineterminator="\n"); w.writeheader(); w.writerows(rows)
    print("%s: %d rows" % (path, len(rows)))


def check():
    bad = 0
    for name, tables in TABLES.items():
        cases = CASES[name]()
        for t in tables:
            rows = [r for r in read(DATA / t) if r.get("set", "test") == "test"]
            cols = [c for c in cases[0] if c in rows[0]]
            a, b = ({tuple(str(r[c]) for c in cols) for r in x} for x in (cases, rows))
            extra = len(a - b) if name != "gemm" else 0          # the GEMM table has only the shapes that ran on the GPU
            ok = not b - a and not extra; bad += not ok
            print("%-34s %5d rows, %s" % (t, len(rows), "generated cases agree" if ok else "%d rows are not generated, %d generated cases are missing" % (len(b - a), extra)))
    return bad


def merge(table, out, files):
    runs = [read(f) for f in files]
    if table in ("pruning", "l2_hit_rate", "vllm"):
        return write(out / TABLES[table][0], [r for x in runs for r in x])
    if table == "gemm":
        short, long = ([r for x in runs for r in x if r["run"] == k] for k in ("short", "sustained"))
        if short:
            write(out / "single_launch/gemm.csv", [{k: v for k, v in r.items() if k != "run"} for r in short])
        if long:
            write(out / "sustained/gemm.csv", [dict(gpu=r["gpu"], shape_id=r["shape_id"], measured_us=r["measured_us"]) for r in long])
    elif table in ("fa3", "fa4"):
        name = {"short": TABLES[table][1], "flushed": TABLES[table][0], "sustained": TABLES[table][2]}
        cases = {r["shape_id"]: r for r in attention(table)}
        extra = {} if table == "fa3" else {"in_paper": 0}
        for run, path in name.items():
            rows = [r for x in runs for r in x if r["run"] == run]
            if rows:
                write(out / path, [{k: v for k, v in dict(r, **{c: cases.get(r["shape_id"], extra)[c] for c in extra}, measured_us=r["measured_us"]).items() if k != "run"} for r in rows])
    else:
        key = lambda r: (r["gpu"], r["case_id"], r["variant"])
        ms = {(c, key(r)): r[c] for x in runs for r in x for c in ("measured_ms", "sustained_ms") if c in r}
        cases = {key(r): {k: v for k, v in r.items() if k not in ("measured_ms", "sustained_ms")} for x in runs for r in x}
        write(out / TABLES[table][0], [dict(r, **{c: ms.get((c, k), "") for c in ("measured_ms", "sustained_ms")}) for k, r in cases.items()])


if __name__ == "__main__":
    args = sys.argv[1:]
    if args in (["-h"], ["--help"]):
        sys.exit(print(__doc__))
    if args[:1] == ["cases"] and len(args) == 2:
        for k, f in CASES.items():
            write(Path(args[1]) / (k + ".csv"), f())
    elif args == ["check"]:
        sys.exit(1 if check() else 0)
    elif args[:1] == ["merge"] and len(args) >= 4 and args[1] in TABLES:
        merge(args[1], Path(args[2]), args[3:])
    else:
        sys.exit(__doc__)
