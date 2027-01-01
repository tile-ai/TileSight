"""Build one extension (_C.so) with the ThunderKittens kernels that run_distributed.py times.

    TK_ROOT=path/to/ThunderKittens python build_distributed.py H200|B200        (commit 4b0aa30d, needs nvcc and PyTorch)

The kernels are the files of kernels/parallel, each in its own namespace. Two kernels are added:
  *_tail    all_gather and reduce_scatter with a smaller block, for the three tensor sizes that the original block does not divide
  offset    the Ulysses all-to-all, where every rank starts with its own peer instead of all ranks starting with peer 0
"""
import os, re, subprocess, sys
from pathlib import Path

if sys.argv[1:] in (["-h"], ["--help"]):
    sys.exit(print(__doc__))
if sys.argv[1:] not in (["H200"], ["B200"]) or "TK_ROOT" not in os.environ:
    sys.exit(__doc__)
HERE, TK = Path(__file__).resolve().parent, Path(os.environ["TK_ROOT"]).resolve()
GPU = {"H200": "H100", "B200": "B200"}[sys.argv[1]]                      # H100 is the ThunderKittens name of the sm_90a target
OFFSET = """
    if constexpr (SCATTER_AXIS == 1 && GATHER_AXIS == 2) {              // attention output: rotate the order of the peers by the rank
        const int per_peer = (G.input.depth() / globals::NUM_DEVICES) * (G.input.rows() / globals::ROW_BLOCK_SIZE) * (G.input.cols() / globals::COL_BLOCK_SIZE);
        const int per_sample = per_peer * globals::NUM_DEVICES, idx = blockIdx.x % per_sample;
        task_idx = (blockIdx.x / per_sample) * per_sample + (idx + G.dev_idx * per_peer) % per_sample;
    }
"""


def replace_once(s, old, new):
    assert s.count(old) == 1, "unexpected ThunderKittens source: " + old
    return s.replace(old, new)


body, names = ['#include "kittens.cuh"\n#include "prototype.cuh"\n#include "pyutils/torchutils.cuh"\n'], []
for op, name in (("all_reduce", "all_reduce"), ("all_gather", "all_gather"), ("reduce_scatter", "reduce_scatter"), ("all_to_all", "all_to_all"), ("ulysses_attn", "ulysses_a2a"),
                 ("ulysses_attn", "offset"), ("ag_gemm", "ag_gemm"), ("gemm_rs", "gemm_rs"), ("all_gather", "all_gather_tail"), ("reduce_scatter", "reduce_scatter_tail")):
    d = TK / "kernels/parallel" / op
    f = next(p for p in (d / ("%s_%s.cu" % (op, GPU.lower())), d / (op + ".cu")) if p.exists())
    s = re.sub(r"^#include .+$", "", f.read_text().split("#include <torch/csrc/utils/pybind.h>")[0], flags=re.M)
    if name == "offset":
        m = re.search(r"^ *int task_idx = blockIdx\.x;.*$", s, flags=re.M)
        assert m, "unexpected ThunderKittens source: task_idx in %s" % f
        s = s[:m.end()] + OFFSET + s[m.end():]
    if name == "gemm_rs" and GPU == "H100":                              # start every tile at stage 0: the kernel assumes that K is a multiple of 256
        loop = "                for (int red_idx = 0; red_idx < num_iters; red_idx++) {"
        s = replace_once(s, "\n" + loop, "\n                stage = 0;\n" + loop)
        s = replace_once(s, "            warp::zero(C_accum);\n", "            warp::zero(C_accum);\n            stage = 0;\n")
    if name == "all_gather_tail":
        s = replace_once(s, "int BLOCK_SIZE = 128;", "int BLOCK_SIZE = 64;")
    if name == "reduce_scatter_tail":
        s = replace_once(s, "int NUM_THREADS = NUM_WARPS * WARP_THREADS;", "int NUM_THREADS = 64;")
    body.append("namespace job_%s {\n%s\n}\n" % (name, s)); names.append(name)
body.append("#include <torch/csrc/utils/pybind.h>\nPYBIND11_MODULE(_C, m) {\n    BIND_TK_PARALLEL_TENSOR(m);\n" + "".join('    m.def("%s", &job_%s::entrypoint);\n' % (n, n) for n in names) + "}\n")
out = HERE / "build"; out.mkdir(exist_ok=True)
(out / "kernels.cu").write_text("\n".join(body))
(out / "Makefile").write_text("SRC := kernels.cu\nOUT := _C.so\nCMD := true\nCONFIG := pytorch\nNVCCFLAGS := -DNDEV=8\ninclude %s/kernels/common.mk\n" % TK)
with open(out / "build.log", "w") as log:
    rc = subprocess.run(["make", "-B", "-C", str(out), "GPU=" + GPU], stdout=log, stderr=subprocess.STDOUT).returncode
print("built build/_C.so" if rc == 0 else "failed, see build/build.log"); sys.exit(rc)
