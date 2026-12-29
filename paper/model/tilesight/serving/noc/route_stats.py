from __future__ import annotations

from dataclasses import dataclass
from dataclasses import field
import numpy as np
from tilesight.serving.noc.noc_topo import Hierarchy
from tilesight.serving.noc.energy_config import NocEnergyConfig
from tilesight.serving.noc.noc_topo import TopoKind
from tilesight.serving.noc.noc_topo import build_extended_bandwidth_matrix
from tilesight.serving.noc.noc_topo import build_extended_bandwidth_matrix_switch_only
from tilesight.serving.noc.noc_energy import build_extended_energy_matrix
from tilesight.serving.noc.noc_energy import build_extended_energy_matrix_switch_only


@dataclass
class RouteStats:

    max_link_src: int
    max_link_dst: int
    max_link_bytes: float
    max_link_bw: float

    # ── Extended matrices [ext_size × ext_size] ──────────────────────────────
    traffic: np.ndarray = field(repr=False)
    bw:      np.ndarray = field(repr=False)
    util:    np.ndarray = field(repr=False)

    # ── Energy ───────────────────────────────────────────────────────────────
    energy_per_bit:      np.ndarray = field(repr=False)  # pJ/bit per link
    noc_energy_pj:       np.ndarray = field(repr=False)  # pJ per link = traffic * 8 * energy_per_bit
    total_noc_energy_pj: float = 0.0


def _build_route_stats_core(
    total_traffic: np.ndarray,
    bw: np.ndarray,
    total_time_s: float,
    h: Hierarchy,
    energy_config: NocEnergyConfig | None,
    switch_only: bool,
) -> RouteStats:
    with np.errstate(divide="ignore", invalid="ignore"):
        util = np.where(bw > 0.0, total_traffic / total_time_s / bw, 0.0)

    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(bw > 0.0, total_traffic / bw, 0.0)
    flat_idx = int(np.argmax(ratio))
    max_i, max_j = divmod(flat_idx, ratio.shape[1])

    effective_energy_cfg = energy_config or h.energy_config
    if switch_only:
        energy_per_bit = build_extended_energy_matrix_switch_only(h, effective_energy_cfg)
    else:
        energy_per_bit = build_extended_energy_matrix(h, effective_energy_cfg)

    noc_energy_pj = np.where(energy_per_bit > 0.0, total_traffic * 8.0 * energy_per_bit, 0.0)
    total_noc_energy_pj = float(np.sum(noc_energy_pj))

    # log.info(
    #     "_build_route_stats_core [%s]: total_time=%.3e s  "
    #     "bottleneck [%d->%d] %.3e B / %.3e B/s  total_noc_energy=%.3e pJ",
    #     "switch_only" if switch_only else "general",
    #     total_time_s,
    #     max_i, max_j,
    #     float(total_traffic[max_i, max_j]),
    #     float(bw[max_i, max_j]),
    #     total_noc_energy_pj,
    # )

    return RouteStats(
        max_link_src        = int(max_i),
        max_link_dst        = int(max_j),
        max_link_bytes      = float(total_traffic[max_i, max_j]),
        max_link_bw         = float(bw[max_i, max_j]),
        traffic             = total_traffic,
        bw                  = bw,
        util                = util,
        energy_per_bit      = energy_per_bit,
        noc_energy_pj       = noc_energy_pj,
        total_noc_energy_pj = total_noc_energy_pj,
    )


def build_route_stats_from_extended(
    traffic_list: list[np.ndarray],
    h: Hierarchy,
    total_time_s: float,
    energy_config: NocEnergyConfig | None = None,
) -> RouteStats:
    switch_only = all(t.kind == TopoKind.SWITCH for t in h.layers)

    if switch_only:
        bw = build_extended_bandwidth_matrix_switch_only(h)
    else:
        bw = build_extended_bandwidth_matrix(h)

    if traffic_list:
        total_traffic: np.ndarray = traffic_list[0].copy()
        for mat in traffic_list[1:]:
            total_traffic += mat
    else:
        total_traffic = np.zeros_like(bw)

    return _build_route_stats_core(total_traffic, bw, total_time_s, h, energy_config, switch_only)
