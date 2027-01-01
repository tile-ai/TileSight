"""One launch of a persistent Triton GEMM (FP16), the kernel profiled by run_l2_hit_rate.py. The launch grid is one block per SM, and every
block takes tiles in turn, ordered in groups of GROUP_M rows."""
import argparse
import torch
import triton
import triton.language as tl


@triton.jit
def matmul_kernel(a, b, c, M, N, K, stride_am, stride_ak, stride_bk, stride_bn, stride_cm, stride_cn, NUM_SMS: tl.constexpr,
                  TILE_M: tl.constexpr, TILE_N: tl.constexpr, TILE_K: tl.constexpr, GROUP_M: tl.constexpr):
    tiles_m, tiles_n = tl.cdiv(M, TILE_M), tl.cdiv(N, TILE_N)
    per_group = GROUP_M * tiles_n
    for tile in tl.range(tl.program_id(0), tiles_m * tiles_n, NUM_SMS):
        first_m = tile // per_group * GROUP_M
        rows = min(tiles_m - first_m, GROUP_M)
        pid_m, pid_n = first_m + tile % rows, tile % per_group // rows
        offs_m, offs_n, offs_k = pid_m * TILE_M + tl.arange(0, TILE_M), pid_n * TILE_N + tl.arange(0, TILE_N), tl.arange(0, TILE_K)
        pa = a + (offs_m % M)[:, None] * stride_am + offs_k[None, :] * stride_ak
        pb = b + offs_k[:, None] * stride_bk + (offs_n % N)[None, :] * stride_bn
        acc = tl.zeros((TILE_M, TILE_N), dtype=tl.float16)
        for k in range(0, tl.cdiv(K, TILE_K)):
            x = tl.load(pa, mask=offs_k[None, :] < K - k * TILE_K, other=0.0)
            y = tl.load(pb, mask=offs_k[:, None] < K - k * TILE_K, other=0.0)
            acc = tl.dot(x, y, acc, out_dtype=tl.float16)
            pa += TILE_K * stride_ak
            pb += TILE_K * stride_bk
        tl.store(c + stride_cm * offs_m[:, None] + stride_cn * offs_n[None, :], acc, mask=(offs_m[:, None] < M) & (offs_n[None, :] < N))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    for x in ("M", "N", "K", "tile_m", "tile_n", "tile_k", "group_m"):
        ap.add_argument(x, type=int)
    p = ap.parse_args()
    a, b = (torch.randn(s, device="cuda", dtype=torch.float16) for s in ((p.M, p.K), (p.K, p.N)))
    c = torch.empty((p.M, p.N), device="cuda", dtype=torch.float16)
    torch.randn((16384, 16384), device="cuda", dtype=torch.float16)            # 512 MB: evicts the inputs from the L2
    sms = torch.cuda.get_device_properties(0).multi_processor_count
    grid = (min(sms, triton.cdiv(p.M, p.tile_m) * triton.cdiv(p.N, p.tile_n)),)
    matmul_kernel[grid](a, b, c, p.M, p.N, p.K, *a.stride(), *b.stride(), *c.stride(), sms, TILE_M=p.tile_m, TILE_N=p.tile_n, TILE_K=p.tile_k,
                        GROUP_M=p.group_m, num_warps=4, num_stages=3)
    torch.cuda.synchronize()
