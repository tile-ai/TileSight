"""Add communication to a kernel: all-gather + GEMM on 8 GPUs, overlapped or one after the other.

usage: python examples/multi_gpu.py [M N K]          B is N columns per GPU, A is split over the GPUs along M
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "refined/model"))
from tilesight.distributed.examples import tk_ag_gemm  # noqa: E402
from tilesight.distributed.node import Collective, Node  # noqa: E402


def main():
    m, n, k = map(int, sys.argv[1:4]) if len(sys.argv) == 4 else (24576, 3072, 4096)
    for gpu in ("h200", "b200"):
        node = Node(gpu, ranks=8)
        print("all-gather + GEMM, %d x %d x %d, 8x %s, sustained load" % (m, n, k, gpu.upper()))
        program, _, kw = tk_ag_gemm(node, m, k, n, comm_sms=8)
        gather = Collective("all_gather", 2 * m * k)                      # bytes of A in BF16
        local = node.compute(program, sms_per_tile=kw["sms_per_tile"], options=kw["options"], data=kw["data"])
        print("  all-gather, then GEMM     %8.2f ms" % (1e3 * node.sequence(gather, local).total_s))
        for sms in (4, 8, 16, 32):
            program, comm, kw = tk_ag_gemm(node, m, k, n, comm_sms=sms)
            print("  overlapped, %2d SMs send  %8.2f ms" % (sms, 1e3 * node.predict(program, comm, **kw).total_s))


if __name__ == "__main__":
    main()
