"""Write a new kernel: C = relu(A @ B + bias), then print its report (see report.py).

usage: python examples/custom_kernel.py [M N K]
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "refined/model"))
import tilesight as sight  # noqa: E402
from report import report  # noqa: E402
from tilesight.arch.h200_sxm import H200_SXM  # noqa: E402

BM, BN, BK, STAGES = 128, 128, 64, 4


def gemm_bias_relu(m, n, k):
    kb = sight.KernelBuilder("main", grid={"n": n // BN, "m": m // BM}, threads=384)
    A, B, C = kb.tensor("A", (m, k), "bf16"), kb.tensor("B", (k, n), "bf16"), kb.tensor("C", (m, n), "bf16")
    Bias = kb.tensor("Bias", (m, n), "bf16")
    a, b = kb.shared("a", (BM, BK), "bf16", stages=STAGES), kb.shared("b", (BK, BN), "bf16", stages=STAGES)
    acc = kb.fragment("acc", (BM, BN), "fp32", carried=True)
    bias, out = kb.fragment("bias", (BM, BN), "bf16"), kb.fragment("out", (BM, BN), "bf16")
    with kb.loop("k", k // BK, stages=STAGES) as loop:
        kb.copy(A["m", "k"], a, name="load_A")
        kb.copy(B["k", "n"], b, name="load_B")
        kb.gemm(a, b, acc, name="mma")
        with loop.epilogue():                            # once per tile, after the loop
            kb.copy(Bias["m", "n"], bias, name="load_bias", engine="ldst")
            # any elementwise work: (operation, count per output element, engine)
            kb.elementwise("bias_relu", [acc, bias], out, (("add", 1.0, "cuda"), ("max", 1.0, "cuda"), ("convert", 1.0, "cuda")))
            kb.copy(out, C["m", "n"], name="store_C", engine="ldst")
    return kb.program()


def main():
    m, n, k = map(int, sys.argv[1:4]) if len(sys.argv) == 4 else (8192, 8192, 1024)
    report(gemm_bias_relu(m, n, k), H200_SXM, "custom_kernel")


if __name__ == "__main__":
    main()
