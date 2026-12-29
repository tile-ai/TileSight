"""Standalone collectives on one NVSwitch node: all-reduce (NVLS), all-gather, reduce-scatter and all-to-all.

    python -m tilesight.examples.collectives
"""

from __future__ import annotations

from ..distributed import B200_NVLINK, H200_NVLINK, switch_collective


def main() -> None:
    size = 1 << 30                                    # bytes of the whole tensor on one GPU
    for link in (H200_NVLINK, B200_NVLINK):
        times = ("%s %.3f ms" % (op, 1e3 * switch_collective(link, op, size, 8))
                 for op in ("all_reduce", "all_gather", "reduce_scatter", "all_to_all"))
        print("%s, 1 GiB, 8 GPUs: %s" % (link.gpu, ", ".join(times)))


if __name__ == "__main__":
    main()
