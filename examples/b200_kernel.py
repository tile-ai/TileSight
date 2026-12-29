"""Write a kernel for the B200: C = relu(A @ B + bias), with the accumulator in tensor memory. One fused kernel or two separate ones?

usage: python examples/b200_kernel.py [M N K]
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "refined/model"))
import tilesight as sight  # noqa: E402
from tilesight.arch.b200 import B200  # noqa: E402
from tilesight.power import predict  # noqa: E402

BM, BN, BK, STAGES = 128, 256, 64, 4
RELU = (("max", 1.0, "cuda"),)


def gemm(m, n, k, fused, order="linear_block_id"):
    """GEMM with bias and ReLU in the epilogue (fused=True), or a plain GEMM."""
    kb = sight.KernelBuilder("main", grid={"n": n // BN, "m": m // BM}, threads=192, requires_arch=("tmem", "tcgen05"), dispatch_order=order)
    A, B, C = kb.tensor("A", (m, k), "bf16"), kb.tensor("B", (k, n), "bf16"), kb.tensor("C", (m, n), "bf16")
    a, b = kb.shared("a", (BM, BK), "bf16", stages=STAGES), kb.shared("b", (BK, BN), "bf16", stages=STAGES)
    acc = kb.tmem("acc", (BM, BN), "fp32", carried=True)              # on the H200, this is kb.fragment(...)
    acc_r, out = kb.fragment("acc_r", (BM, BN), "fp32"), kb.fragment("out", (BM, BN), "bf16")
    with kb.loop("k", k // BK, stages=STAGES) as loop:
        kb.copy(A["m", "k"], a, name="load_A")
        kb.copy(B["k", "n"], b, name="load_B")
        kb.gemm(a, b, acc, name="mma", actor="mma")
        with loop.epilogue():
            kb.copy(acc, acc_r, name="tmem_load")                     # tensor memory -> registers
            if fused:
                Bias, bias = kb.tensor("Bias", (m, n), "bf16"), kb.fragment("bias", (BM, BN), "bf16")
                kb.copy(Bias["m", "n"], bias, name="load_bias")
                kb.add(acc_r, bias, acc_r, name="add_bias")
                kb.elementwise("relu", [acc_r], acc_r, RELU)
            kb.cast(acc_r, out, name="to_bf16")
            kb.copy(out, C["m", "n"], name="store_C")
    return kb.program()


def bias_relu(m, n):
    """The same bias and ReLU as a kernel of its own."""
    kb = sight.KernelBuilder("main", grid={"n": n // BN, "m": m // BM}, threads=256)
    C, Bias, D = (kb.tensor(x, (m, n), "bf16") for x in ("C", "Bias", "D"))
    c, bias, out = (kb.fragment(x, (BM, BN), "bf16") for x in ("c", "bias", "out"))
    kb.copy(C["m", "n"], c, name="load_C")
    kb.copy(Bias["m", "n"], bias, name="load_bias")
    kb.add(c, bias, out, name="add_bias")
    kb.elementwise("relu", [out], out, RELU)
    kb.copy(out, D["m", "n"], name="store_D")
    return kb.program()


def main():
    m, n, k = map(int, sys.argv[1:4]) if len(sys.argv) == 4 else (8192, 8192, 1024)
    kw = dict(data="gaussian_bf16", options=sight.Options(cache="fast", ii_mode="resource_ii"), context=sight.Context(latency_model="arch"))
    fused, plain, extra = (predict(p, B200().set_to_microbench(), **kw) for p in (gemm(m, n, k, True), gemm(m, n, k, False), bias_relu(m, n)))
    print("relu(A @ B + bias), %d x %d x %d, BF16, B200, sustained load" % (m, n, k))
    for name, p in (("GEMM", plain), ("bias + ReLU", extra), ("fused kernel", fused)):
        print("  %-13s %8.1f us   %5.0f MHz  %5.0f W" % (name, 1e6 * p.kernel_body_s, p.f_eff_hz / 1e6, p.power_w))
    print("  fused is %.2fx as fast as the two kernels" % ((plain.kernel_body_s + extra.kernel_body_s) / fused.kernel_body_s))


if __name__ == "__main__":
    main()
