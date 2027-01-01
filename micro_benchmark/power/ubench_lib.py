"""Calibrate a PowerModel from power_ubench runs (run_ubench.py).

Every run is one long kernel with a known event rate per unit, a measured in-kernel clock f, board power P
(energy-counter slope) and GPU temperature T. With the V-F slope s fixed, the model is linear in its other
parameters:

    P_i = P_const + P_leak * v_i + k_T * (T_i - T_ref) * v_i + v_i^2 f_i (c_chip + c_sm n_i)
          + v_i^2 sum_u e_u r_ui + sum_m e_m r_mi,          v_i = 1 - s (f_ref - f_i) / f_ref

so s is found by a 1-D search and the rest by non-negative least squares on each candidate s.
Uncapped runs (f at the load ceiling) pin the energies; runs at the power cap (different f at P = eta*P_cap)
pin s. Energies are per data pattern where the calibration has them (tensor / FFMA / SMEM / L2 / DRAM).
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from tilesight.power.model import PowerModel, board_model

# power_ubench mode -> power events the run exercises (rate of the role, in its unit)
MODE_EVENTS = {
    "mma_f16": ("tensor_flop",),
    "mma_f16h": ("tensor_flop_f16acc",),
    "mma_bf16": ("tensor_flop_bf16",),  # own column: bf16 operands toggle less than fp16 (500 vs 540 W at 2.43 GHz)
    "mma_fp8": ("tensor_flop_fp8",),
    "ffma": ("ffma_flop",),
    "sfu": ("sfu_op",),
    "lds": ("smem_byte",),
    "ldsm": ("smem_byte",),     # ldmatrix: same SMEM read path as ld.shared
    "l2cp": ("l2cp_byte",),     # cp.async L2 -> SMEM fill: L2 read, crossbar and SMEM write as one event
    "l2rd": ("l2_byte",),
    "dramrd": ("l2_byte", "dram_rd_byte"),
    "dramwr": ("l2_byte", "dram_wr_byte"),
    "spin": (),
    "sleep": (),
}
MEM = ("l2_byte", "dram_rd_byte", "dram_wr_byte")


@dataclass
class Run:
    mode: str
    mode2: str
    sms: int
    pattern: str
    f_hz: float
    p_w: float
    t_c: float
    rates: Dict[str, float]
    tag: str
    capped: bool          # board power at the cap (P >= board_frac * power limit), clock not locked
    raw: dict
    lock: str = ""        # "base": SM clock locked by ncu --clock-control base (tag prefix N_base)
    limiter: str = ""     # "board" (= capped), "other" (power-policy clock reduction below the board cap), ""
    rel: float = 0.0      # fraction of the window with the NVML "reliability" perf policy active (0..1)

    @property
    def key(self):
        return "%s%s/%s/%d/%s" % (self.mode, "+" + self.mode2 if self.mode2 != "none" else "", self.pattern, self.sms,
                                  self.tag)


def load_runs(paths: Iterable[str], p_field: str = "p_energy_w", cap_frac: float = 0.2,
              board_frac: float = 0.97) -> List[Run]:
    runs = []
    for path in paths:
        for line in open(path):
            d = json.loads(line)
            s = d.get("summary", {})
            if d["mode"] == "idle" or s.get("clk_steady_mhz") is None or s.get(p_field) is None:
                continue
            rates: Dict[str, float] = {}
            for r, mode in ((0, d["mode"]), (1, d.get("mode2", "none"))):
                if mode == "none":
                    continue
                v = s.get("rate%d_per_s" % r)
                if v is None or not math.isfinite(v):
                    continue
                for ev in MODE_EVENTS.get(mode, ()):
                    rates[ev] = rates.get(ev, 0.0) + v
            # On B6000 the 600 W board cap does not show in the perf-policy counters or the clock-event reasons
            # (the clock simply settles where the board power is at the limit); a power-policy reduction below
            # the board cap does (SW power cap reason, PERF_POLICY_POWER), e.g. fp8 tensor work with random bits.
            lock = "base" if d.get("tag", "").startswith("N_base") else ""
            p_lim = (d.get("power_limit_mw") or 0) / 1e3
            limiter = ""
            if not lock and p_lim and s[p_field] >= board_frac * p_lim:
                limiter = "board"
            elif not lock and ((s.get("frac_pol_power_ns") or 0.0) > cap_frac or (s.get("reasons_or") or 0) & 0x4):
                limiter = "other"
            rel = min(1.0, max(0.0, s.get("frac_pol_reliability_ns") or 0.0))
            runs.append(Run(d["mode"], d.get("mode2", "none"), d["sms"], d["pattern"], s["clk_steady_mhz"] * 1e6,
                            s[p_field], s.get("t_gpu_c") or float("nan"), rates, d.get("tag", ""),
                            limiter == "board", d, lock, limiter, rel))
    return runs


def _event_columns(runs: Sequence[Run], per_pattern: Sequence[str]) -> List[Tuple[str, str]]:
    """(event, pattern) columns: per-pattern energies for events in ``per_pattern``, one shared column otherwise."""
    cols = set()
    for r in runs:
        for ev in r.rates:
            cols.add((ev, r.pattern if ev in per_pattern else "*"))
    return sorted(cols)


def design(runs: Sequence[Run], s: float, f_ref: float, t_ref: float, cols, use_temp=True, mem=MEM,
           rel_offset: float = 0.0, k_temp_fixed: Optional[float] = None):
    """Design matrix of the linear part. ``mem``: events whose energy does not scale with the core voltage.
    v = 1 - s (f_ref - f) / f_ref + rel_offset * rel. With ``k_temp_fixed`` the temperature term is known and
    moved to the left-hand side (y = P - k_T (T - T_ref) v)."""
    X, y, names = [], [], ["p_const", "p_leak", "c_chip", "c_sm"] + (["k_temp"] if use_temp and k_temp_fixed is None
                                                                     else [])
    names += ["e:%s:%s" % c for c in cols]
    for r in runs:
        v = 1.0 - s * (f_ref - r.f_hz) / f_ref + rel_offset * r.rel
        row = [1.0, v, v * v * r.f_hz, v * v * r.f_hz * r.sms]
        dt = (r.t_c - t_ref) if math.isfinite(r.t_c) else 0.0
        if use_temp and k_temp_fixed is None:
            row.append(dt * v)
        for ev, pat in cols:
            rate = r.rates.get(ev, 0.0) if pat in ("*", r.pattern) else 0.0
            row.append(rate * (1.0 if ev in mem else v * v))
        X.append(row)
        y.append(r.p_w - (k_temp_fixed * dt * v if (use_temp and k_temp_fixed is not None) else 0.0))
    return np.asarray(X), np.asarray(y), names


PER_PATTERN = ("tensor_flop", "tensor_flop_f16acc", "tensor_flop_bf16", "tensor_flop_fp8", "ffma_flop", "smem_byte",
               "l2_byte", "l2cp_byte", "dram_rd_byte", "dram_wr_byte")


def fit(runs: Sequence[Run], f_ref: float, t_ref: float = 50.0, per_pattern=PER_PATTERN, slopes=None, use_temp=True,
        leak_free=False, mem=MEM, rel_offsets=(0.0,), k_temp_fixed: Optional[float] = None):
    """Returns (best slope, coefficient dict, residuals, rmse, best rel offset) using NNLS for each (slope, rel
    offset) on the grid. With k_temp_fixed the coefficient dict carries it as "k_temp"."""
    from scipy.optimize import nnls

    cols = _event_columns(runs, per_pattern)
    best = None
    grid = [(s, dc) for s in (slopes if slopes is not None else np.linspace(0.0, 2.5, 51)) for dc in rel_offsets]
    for s, dc in grid:
        X, y, names = design(runs, s, f_ref, t_ref, cols, use_temp, mem, dc, k_temp_fixed)
        # column scaling for conditioning
        sc = np.maximum(np.abs(X).max(axis=0), 1e-30)
        Xs = X / sc
        if leak_free:  # p_leak fixed at 0: drop the column
            Xs[:, 1] = 0.0
        # the temperature term may be negative in principle but leakage grows with T: keep NNLS (>= 0)
        coef, _ = nnls(Xs, y)
        coef = coef / sc
        res = y - X @ coef
        rmse = float(np.sqrt(np.mean(res ** 2)))
        if best is None or rmse < best[3]:
            d = dict(zip(names, coef))
            if use_temp and k_temp_fixed is not None:
                d["k_temp"] = k_temp_fixed
            best = (float(s), d, res, rmse, float(dc))
    return best


def to_power_model(name: str, s: float, coef: Dict[str, float], f_ref: float, f_ceiling: float, p_cap: float,
                   eta: float, t_ref: float, default_pattern: str = "gauss", provenance=None, mem=MEM,
                   rel_offset: float = 0.0, **state) -> PowerModel:
    """The fitted coefficients as a PowerModel (model.board_model): energies at the default pattern, the other
    patterns as per-class data factors. ``state``: f_ceiling_rel_hz, t_rel_c, thermal_t0_c, thermal_r_c_per_w."""
    e_core, e_mem, pattern_scale = {}, {}, {}
    per = {}
    for k, v in coef.items():
        if not k.startswith("e:"):
            continue
        _, ev, pat = k.split(":", 2)
        per.setdefault(ev, {})[pat] = v
    for ev, d in per.items():
        base = d.get(default_pattern, d.get("*"))
        if base is None:
            base = next(iter(d.values()))
        (e_mem if ev in mem else e_core)[ev] = base
        for pat, v in d.items():
            if pat not in ("*", default_pattern) and base > 0:
                pattern_scale.setdefault(pat, {})[ev] = v / base
    return board_model(name, p_cap_w=p_cap, eta=eta, f_ref_hz=f_ref, f_ceiling_hz=f_ceiling,
                       p_const_w=coef["p_const"], p_leak_w=coef["p_leak"], k_temp_w_per_c=coef.get("k_temp", 0.0),
                       t_ref_c=t_ref, c_chip=coef["c_chip"], c_sm=coef["c_sm"], e_core=e_core, e_mem=e_mem,
                       vf_slope=s, rel_offset=rel_offset, pattern_scale=pattern_scale,
                       provenance=dict(provenance or {}), **state)
