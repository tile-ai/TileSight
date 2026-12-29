"""Ulysses attention on eight GPUs: Q/K/V exchange, causal attention on whole sequences, exchange of the output.

    python -m tilesight.examples.ulysses

The kernel sequence follows ThunderKittens ``kernels/parallel/ulysses_attn``; the attention of one rank is ``fa3_program``
on H200 and ``fa4_sm100_program`` on B200 (``tilesight/distributed/ulysses.py``).
"""

from __future__ import annotations

from ..distributed import B200_NVLINK, H200_NVLINK, Ulysses


def main() -> None:
    case = Ulysses(batch=1, seq_len=32768, heads=128)
    for link in (H200_NVLINK, B200_NVLINK):
        p = case.predict(link)
        print("%s: %.3f ms, attention %.3f ms, each of 4 exchanges %.3f ms"
              % (link.gpu, 1e3 * p.total_s, 1e3 * p.attention.kernel_body_s, 1e3 * p.exchange_s))


if __name__ == "__main__":
    main()
