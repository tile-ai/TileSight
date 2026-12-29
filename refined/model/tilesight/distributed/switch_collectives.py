"""Time of a standalone collective on the GPUs of one NVSwitch node. See docs/features.md."""
from __future__ import annotations

import math

from .nvlink import NVLinkProfile, Transfer, nvlink_payload
from .nvls import all_reduce_nvls


def switch_collective(profile: NVLinkProfile, op: str, size: int, ranks: int = 8, *,
                      launch_s: float = 10e-6, hop_s: float = 2.5e-6) -> float:
    """Seconds, including three launches (barrier, kernel, barrier).

    size is the full tensor of one rank, with its own shard: the output of
    all_gather, the input of the other operations. Its own shard uses the link
    in all_gather and reduce_scatter, but not in all_to_all.
    all_reduce needs an NVLS calibration, which exists for eight GPUs only.
    """
    if not all(math.isfinite(t) and t >= 0 for t in (launch_s, hop_s)):
        raise ValueError("invalid launch or hop time")
    if op == "all_reduce":
        body = all_reduce_nvls(profile, size, ranks, overhead_s=0.)
    elif op == "all_gather":
        body = hop_s + Transfer(profile, "multicast", size, ranks).link_s
    elif op == "all_to_all":
        body = hop_s + Transfer(profile, "store", size, ranks).link_s
    elif op == "reduce_scatter":
        payload = nvlink_payload("reduce_load", size, ranks)
        # log2(ranks) halving stages, then the local accumulation reads and writes one shard.
        body = (math.ceil(math.log2(ranks)) * hop_s + max(payload.tx, payload.rx) / (profile.link_gbs * 1e9)
                + 2 * size / ranks / (profile.hbm_gbs * 1e9))
    else:
        raise ValueError("unsupported collective: " + op)
    return body + 3 * launch_s
