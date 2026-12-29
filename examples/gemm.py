"""Describe a GEMM as a tile program, predict its time, then let the power model choose the clock (H200, CPU only).

usage: python examples/gemm.py [M N K]
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "refined/model"))
import tilesight as sight  # noqa: E402
from tilesight.arch.h200_sxm import H200_SXM  # noqa: E402
from tilesight.power import predict, predict_run  # noqa: E402

TILE, STEP, STAGES = 128, 64, 4          # 128 x 128 output tile per CTA, 64 columns of A per loop iteration, 4 buffered stages


def gemm(m, n, k):
    kb = sight.KernelBuilder("main", grid={"n": n // TILE, "m": m // TILE}, threads=384)
    A, B, C = kb.tensor("A", (m, k), "bf16"), kb.tensor("B", (k, n), "bf16"), kb.tensor("C", (m, n), "bf16")
    a = kb.shared("a", (TILE, STEP), "bf16", stages=STAGES)
    b = kb.shared("b", (STEP, TILE), "bf16", stages=STAGES)
    acc, out = kb.fragment("acc", (TILE, TILE), "fp32", carried=True), kb.fragment("out", (TILE, TILE), "bf16")
    with kb.loop("k", k // STEP, stages=STAGES) as loop:
        kb.copy(A["m", "k"], a, name="load_A")
        kb.copy(B["k", "n"], b, name="load_B")
        kb.gemm(a, b, acc, name="mma")
        with loop.epilogue():
            kb.cast(acc, out, name="cast")
            kb.copy(out, C["m", "n"], name="store_C")
    return kb.program()


def main():
    m, n, k = map(int, sys.argv[1:4]) if len(sys.argv) == 4 else (8192, 8192, 8192)
    program, arch = gemm(m, n, k), H200_SXM().set_to_microbench()
    kw = dict(options=sight.Options(cache="fast", ii_mode="resource_ii"), context=sight.Context(latency_model=sight.H200_SXM_LATENCY))
    t = sight.analyze(program, arch, **kw).launches["main"].kernel_body_s
    p = predict(program, arch, data="gaussian", **kw)          # back-to-back launches under the 700 W limit
    r = predict_run(program, arch, launches=10, warmup=5, data="gaussian", **kw).mean_s          # from an idle GPU
    tflops = 2e-12 * m * n * k
    print("GEMM %d x %d x %d, BF16, H200" % (m, n, k))
    print("  fixed clock : %9.1f us  %6.0f TFLOP/s   SM clock %.0f MHz" % (1e6 * t, tflops / t, arch.max_freq / 1e6))
    print("  short run   : %9.1f us  %6.0f TFLOP/s   launches 6 to 15 on an idle GPU" % (1e6 * r, tflops / r))
    print("  sustained   : %9.1f us  %6.0f TFLOP/s   SM clock %.0f MHz, board power %.0f W, limited by: %s"
          % (1e6 * p.kernel_body_s, tflops / p.kernel_body_s, p.f_eff_hz / 1e6, p.power_w, p.solution.limited_by))


if __name__ == "__main__":
    main()
