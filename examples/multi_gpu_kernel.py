"""relu(A @ B + bias) from b200_kernel.py on 8 GPUs, with A split over the GPUs.

usage: python examples/multi_gpu_kernel.py [M N K]          N columns per GPU
"""
import sys

import tilesight as sight
from b200_kernel import BM, BN, gemm
from tilesight.distributed.node import AllGather, Collective, CopyEngine, Multicast, Node
from tilesight.distributed.orders import local_first

RANKS = 8


def main():
    m, n, k = map(int, sys.argv[1:4]) if len(sys.argv) == 4 else (16384, 4096, 4096)
    node = Node("b200", ranks=RANKS)
    # every GPU starts with the tiles whose rows of A it already has
    program = gemm(m, n, k, True, order=local_first(m // BM, n // BN, RANKS, group=8))
    kw = dict(data="gaussian_bf16", options=sight.Options(cache="fast", ii_mode="resource_ii"))
    print("all-gather A, then relu(A @ B + bias), %d x %d x %d, 8x B200, sustained load" % (m, n, k))
    local = node.compute(program, **kw)
    print("  %-36s %7.3f ms" % ("one after the other", 1e3 * node.sequence(Collective("all_gather", 2 * m * k), local).total_s))
    for name, engine in (("overlapped, copy engines", CopyEngine()), ("overlapped, 8 SMs multicast A", Multicast(sms=8, tile=(256, 128))), ("overlapped, 32 SMs multicast A", Multicast(sms=32, tile=(256, 128)))):
        p = node.predict(program, AllGather("A", dim=0, engine=engine), **kw)
        print("  %-36s %7.3f ms   limited by: %s, %.0f W per GPU" % (name, 1e3 * p.total_s, p.bottleneck, p.power_w))


if __name__ == "__main__":
    main()
