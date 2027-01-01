"""Times of every configuration of the AG+GEMM search spaces (BF16).

    torchrun --standalone --nproc_per_node=8 run_pruning.py H200 TK --out tk.csv         ThunderKittens, build first with build_pruning.py
    torchrun --standalone --nproc_per_node=8 run_pruning.py H200 TD --out td.csv         Triton-distributed, and NCCL all-gather + Triton GEMM

The configurations come from ../../data/sustained/pruning.csv. Five rounds, each in a new random order that is the same on all ranks.
Per configuration: 5 warm-up and 20 timed iterations between two CUDA events, without a cache flush. Result: mean over the ranks, median over the rounds.
Every binary is checked once against PyTorch.
"""
import argparse, csv, importlib.util, os, random, statistics as st
from collections import defaultdict
from pathlib import Path

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("gpu", choices=["H200", "B200"]); ap.add_argument("framework", choices=["TK", "TD"]); ap.add_argument("--out", required=True)
ap.add_argument("--set", default="test"); ap.add_argument("--shape", nargs="+"); ap.add_argument("--rounds", type=int, default=5)
a = ap.parse_args()
import torch  # noqa: E402
import torch.distributed as dist  # noqa: E402

HERE, RANK, P = Path(__file__).resolve().parent, int(os.environ["LOCAL_RANK"]), int(os.environ["WORLD_SIZE"])
torch.cuda.set_device(RANK)
if a.framework == "TK":
    dist.init_process_group("nccl", device_id=torch.device("cuda", RANK))
    GROUP = dist.group.WORLD
else:
    import nvshmem.core
    from triton_dist.kernels.nvidia.allgather_gemm import ag_gemm, create_ag_gemm_context, gemm_persistent
    from triton_dist.utils import initialize_distributed
    GROUP = initialize_distributed()
NUM = ("M", "K", "N", "tile_m", "tile_n", "tile_k", "stages", "group_m", "comm_sms", "index")
rows = [{k: int(v) if k in NUM else v for k, v in r.items()} for r in csv.DictReader(open(HERE.parents[1] / "data/sustained/pruning.csv")) if (r["gpu"], r["ranks"]) == (a.gpu, str(P))]
rows = [r for r in rows if (r["framework"] == "TK") == (a.framework == "TK")]
spaces = defaultdict(list)
for r in rows:
    if r["set"] == a.set and (not a.shape or r["shape"] in a.shape):
        spaces[r["shape"]].append(r)
assert spaces, "no configurations in pruning.csv"
modules = {}


def module(x):
    name = "%s_p%d_g%d_s%d_n%d" % (a.gpu, P, x["group_m"], x["stages"], x["tile_n"])
    if name not in modules:
        spec = importlib.util.spec_from_file_location(name + "._C", HERE / "build" / name / "_C.so")
        modules[name] = importlib.util.module_from_spec(spec); spec.loader.exec_module(modules[name])
    return modules[name]


if a.framework == "TK":                                   # the first configuration registers the tensor type
    first = module(min(rows, key=lambda x: (x["group_m"], x["stages"], x["tile_n"])))


def sync():
    torch.cuda.synchronize(); dist.barrier(group=GROUP)


class Problem:
    def __init__(self, x, seed):
        m, k, n = self.size = x["M"], x["K"], x["N"]
        rng = torch.Generator(device="cuda").manual_seed(seed * 10 + RANK)
        rand = lambda *s: torch.randn(s, dtype=torch.bfloat16, device="cuda", generator=rng) * k ** -0.25
        self.local, w = rand(m // P, k), rand(n, k)
        self.gathered = torch.empty((m, k), dtype=torch.bfloat16, device="cuda")
        dist.all_gather_into_tensor(self.gathered, self.local, group=GROUP)
        self.ref = self.gathered @ w.T
        self.w = w if a.gpu == "B200" or a.framework == "TD" else w.T.contiguous()          # the H200 kernel takes B as K x N
        if a.framework == "TK":
            tensor = lambda s, t: first.TKParallelTensor(s, dtype=t, local_rank=RANK, local_world_size=P, multicast=True)
            self.a, self.bar, self.y = tensor((m, k), torch.bfloat16), tensor((2, 1024, 1024), torch.int), torch.empty_like(self.ref)
            self.a.data_.zero_(); self.bar.data_.zero_()
            self.a.data_[RANK * (m // P):(RANK + 1) * (m // P)].copy_(self.local)
        else:
            self.ctx = create_ag_gemm_context(self.local, self.w, RANK, P, max_M=m, num_local_ranks=P, for_correctness=False, ag_intranode_stream=torch.cuda.Stream(priority=-1))
        sync()

    def launch(self, x):
        if a.framework == "TK":
            m = module(x)

            def f():
                m.all_gather_matmul(self.a, self.w, self.y, self.bar, x["comm_sms"])
                return self.y
            return f
        c = self.ctx
        c.BLOCK_M, c.BLOCK_N, c.BLOCK_K, c.stages, c.GROUP_SIZE_M = x["tile_m"], x["tile_n"], x["tile_k"], x["stages"], x["group_m"]
        if x["framework"] == "TD":
            return lambda: ag_gemm(self.local, self.w, ctx=c, persistent=True, autotune=False)

        def f():
            dist.all_gather_into_tensor(self.gathered, self.local, group=GROUP)
            return gemm_persistent(self.gathered, self.w, ctx=c, autotune=False)
        return f

    def check(self, f, x):
        y = f(); torch.cuda.synchronize()
        bad = torch.tensor(int(((y - self.ref).float().norm() / self.ref.float().norm()).item() > 0.005), device="cuda")
        dist.all_reduce(bad, group=GROUP)
        assert bad.item() == 0, ("wrong result", x)

    def close(self):
        sync()
        if a.framework == "TD":
            self.ctx.finailize()                            # the name in Triton-distributed


checked, times = set(), defaultdict(list)
for rep in range(1, a.rounds + 1):
    rng = random.Random(rep)
    for shape in rng.sample(sorted(spaces), len(spaces)):
        p = Problem(spaces[shape][0], sorted(spaces).index(shape) + 1)
        for x in rng.sample(spaces[shape], len(spaces[shape])):
            f, key = p.launch(x), tuple(x[k] for k in ("framework", "tile_m", "tile_n", "stages", "group_m"))
            if key not in checked:
                p.check(f, x); checked.add(key)
            s, e = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            for _ in range(5):
                f()
            sync(); s.record()
            for _ in range(20):
                f()
            e.record(); e.synchronize()
            ms = torch.tensor(s.elapsed_time(e) / 20, device="cuda", dtype=torch.float64)
            dist.all_reduce(ms, group=GROUP)
            times[shape, x["framework"], x["index"]].append(ms.item() / P)
        p.close()
        if RANK == 0:
            print("round", rep, shape, flush=True)
if RANK == 0:
    with open(a.out, "w", newline="") as f:
        cols = list(spaces[next(iter(spaces))][0]); w = csv.DictWriter(f, cols, lineterminator="\n"); w.writeheader()
        for s in spaces.values():
            w.writerows(dict(x, measured_ms=st.median(times[x["shape"], x["framework"], x["index"]])) for x in s)
if a.framework == "TD":
    nvshmem.core.finalize()
dist.destroy_process_group()
