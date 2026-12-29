"""Board power as a function of clock and activity, and the clock a power-capped GPU settles at.

  die     P_die = c0 + (L (1 + lam (T - T_ref)) + k_T (T - T_ref)) v^b                       static + leakage
                + v^2 f_eff c_chip + busy v^2 ( e_cycle N_sm f_eff + sum_u e_u d_u r_u )     clock trees, events
  memory  P_mem = m0 + kappa P_die + busy ( sum_m e_m d_m r_m + e_act (1 - exp(-(r_read + r_write) / R0)) )
  board   P = P_die + P_mem + E_endpoint / (duration + gap)

  f_t    target clock of the power controller (the clock NVML reports); the core voltage follows it
  f_eff  effective SM clock (what clock64 counts; the kernel's speed follows it): f_eff = rho(f_t) f_t while the
         tensor pipe is busy (H200 wgmma: 0.90-0.96, a hardware slowdown NVML does not report; B6000 mma.sync: 1),
         f_eff = f_t otherwise. MI210 instead solves f_t = f_eff + clock_loss(activity(f_eff)),
         including non-tensor activity; the ratio and activity-loss models are mutually exclusive.
  v      V(f_t) / V(f_ref): the voltage-frequency curve, piecewise linear through knots, plus rel_v_offset in the
         reliability state (B6000: chip below rel_below_c, a higher-voltage curve and a lower ceiling f_max_rel_hz)
  r_u    events per second of class u (activity.py); e_u energy per event at v = 1; busy = duration / (duration + gap)
  d_u    operand-data factor of u for the kernel's data class (1 = reference data): looked up per event class, then
         per group of the class (activity.EVENT_GROUP)
  e_act  HBM link / PHY activation power, saturating in DRAM bandwidth (R0)

The controller lowers f_t from the load ceiling (f_max_hz, or f_max_rel_hz in the reliability state) until the
estimates it limits are within their limits (both increase with f_t):
  A  board power                                       P(f_t)                          <= p_set_w
  B  die-power estimate, partly blind to operand data  P_die(f_t) + alpha sum_{u in tensor} v^2 e_u (1 - d_u) r_u
                                                                                       <= die_limit_w (None: absent)
B binds on H200 for low-entropy data (zeros, small integers): the controller's tensor-power estimate does not see
that those operands toggle less.  Every term is a physical quantity; calib/<arch>.json holds the values fitted from
microbenchmarks.  Terms a machine does not show are neutral in its calibration (B6000: no limiter B, rho = 1, no
HBM activation term; H200: no reliability state, c_chip = 0).
"""
import dataclasses
import json
import math
import os
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Optional, Tuple

from .activity import EVENT_GROUP, Activity

CALIB_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "calib")

# activity classes "<class>@<pad>" of tile padding with one zero operand (activity.py, "Tile padding")
PADDING_CLASSES = ("pad_m", "pad_n")
# data-class names used by the calibration scripts of the two machines -> one name
DATA_ALIASES = {"gauss": "gaussian", "sparse:0.5": "sparse50", "sparse:0.9": "sparse90"}


def canonical_data(name: str) -> str:
    return DATA_ALIASES.get(name, name)


def _interp(knots: Tuple[Tuple[float, float], ...], x: float) -> float:
    if x <= knots[0][0]:
        return knots[0][1]
    for (x0, y0), (x1, y1) in zip(knots, knots[1:]):
        if x <= x1:
            return y0 + (y1 - y0) * (x - x0) / (x1 - x0)
    return knots[-1][1]


@dataclass(frozen=True)
class VFCurve:
    """Normalised core voltage v(f) = V(f) / V(f_ref): piecewise linear through (f_hz, v) knots, flat outside."""

    knots: Tuple[Tuple[float, float], ...]

    def __call__(self, f_hz: float) -> float:
        return _interp(self.knots, f_hz)


@dataclass(frozen=True)
class PowerBreakdown:
    f_target_hz: float
    f_eff_hz: float
    v: float
    static_w: float                    # die static + leakage
    sm_cycle_w: float                  # per-SM clock trees (busy share)
    die_w: Tuple[Tuple[str, float], ...]
    mem_w: Tuple[Tuple[str, float], ...]
    busy_frac: float
    die_total_w: float
    mem_total_w: float
    total_w: float
    die_estimate_w: float              # limiter B's estimate
    leak_w: float = 0.0                # leakage part of static_w
    chip_cycle_w: float = 0.0          # chip-wide clock trees (always on)
    temp_c: float = float("nan")
    rel: float = 0.0                   # 1 in the reliability state
    endpoint_w: float = 0.0            # additional board load, outside the die estimate

    def terms(self) -> Dict[str, float]:
        """Every term in W, flat: static, leak, clock, the event classes, the memory-rail constants, total."""
        out = {"static": self.static_w - self.leak_w, "leak": self.leak_w,
               "clock": self.chip_cycle_w + self.sm_cycle_w}
        out.update(dict(self.die_w))
        out.update({k: w for k, w in self.mem_w if w})
        mem_rest = self.mem_total_w - sum(w for _k, w in self.mem_w)
        if mem_rest:
            out["mem_static"] = mem_rest
        if self.endpoint_w:
            out["endpoint"] = self.endpoint_w
        out["total"] = self.total_w
        return out

    def to_dict(self) -> Dict[str, Any]:
        return {"f_target_hz": self.f_target_hz, "f_eff_hz": self.f_eff_hz, "v": self.v, "static_w": self.static_w,
                "sm_cycle_w": self.sm_cycle_w, "die_w": dict(self.die_w), "mem_w": dict(self.mem_w),
                "busy_frac": self.busy_frac, "die_total_w": self.die_total_w, "mem_total_w": self.mem_total_w,
                "total_w": self.total_w, "die_estimate_w": self.die_estimate_w, "leak_w": self.leak_w,
                "chip_cycle_w": self.chip_cycle_w, "temp_c": self.temp_c, "rel": self.rel,
                **({"endpoint_w": self.endpoint_w} if self.endpoint_w else {})}


@dataclass(frozen=True)
class ClockSolution:
    f_target_hz: float
    f_eff_hz: float
    power: PowerBreakdown
    limited_by: str            # "f_max" (load ceiling), "board" (limiter A), "die_estimate" (limiter B) or "f_min"
    activity: Activity
    iterations: int
    temp_c: float = float("nan")

    @property
    def capped(self) -> bool:
        return self.limited_by in ("board", "die_estimate", "f_min")

    def to_dict(self) -> Dict[str, Any]:
        return {"f_target_hz": self.f_target_hz, "f_eff_hz": self.f_eff_hz, "limited_by": self.limited_by,
                "power": self.power.to_dict(), "activity": self.activity.to_dict(), "iterations": self.iterations,
                "temp_c": self.temp_c}


def _opt_float(x: Any) -> Optional[float]:
    return None if x is None else float(x)


@dataclass(frozen=True)
class PowerModel:
    arch: str
    f_max_hz: float                       # load ceiling: the clock with no limiter active
    f_min_hz: float
    p_limit_w: float                      # enforced board power limit (NVML)
    p_set_w: float                        # limiter A: board power the controller holds when capped
    die_limit_w: Optional[float]          # limiter B threshold (None: no limiter B)
    die_limit_tensor_data_blind: float    # limiter B: share of the tensor data saving its estimate ignores
    die_static_w: float
    p_leak_w: float
    leak_exp: float
    leak_temp_per_c: float                # leakage growth per C, relative to p_leak_w
    t_ref_c: float
    vf: VFCurve
    e_cycle_j: float                      # per active SM and cycle at v = 1
    e_die_j: Tuple[Tuple[str, float], ...]
    mem_static_w: float
    mem_die_coupling: float
    e_mem_j: Tuple[Tuple[str, float], ...]
    mem_act_w: float
    mem_act_r0: float
    tensor_clock_ratio: Tuple[Tuple[float, float], ...] = ()    # (f_t, f_eff / f_t) knots for tensor work; () = 1
    data_factors: Tuple[Tuple[str, Tuple[Tuple[str, float], ...]], ...] = ()   # data -> ((class or group, factor),)
    default_temp_c: float = 60.0
    provenance: Tuple[Tuple[str, Any], ...] = field(default_factory=tuple)
    # ---- terms some machines need (neutral defaults)
    name: str = ""                        # calibration id (default: arch)
    event_set: str = "h200"               # activity.py event classes this calibration is defined over
    activity_options: Tuple[Tuple[str, Any], ...] = ()          # extraction options the calibration assumes
    c_chip_j: float = 0.0                 # chip-wide clock-tree energy per cycle at v = 1 (always on)
    leak_temp_w_per_c: float = 0.0        # leakage growth per C at v = 1, absolute
    kernel_dyn_scale: float = 1.0         # tier 2 (B200): real kernels' dynamic die power / microbenchmarks' (control
                                          # work the microbenchmarks do not exercise)
    rel_v_offset: float = 0.0             # voltage offset of the reliability state
    rel_below_c: Optional[float] = None   # reliability state below this chip temperature
    f_max_rel_hz: Optional[float] = None  # load ceiling in the reliability state
    thermal_t0_c: Optional[float] = None  # steady chip temperature T = t0 + r P under the calibration protocol
    thermal_r_c_per_w: Optional[float] = None
    predict_grid_ghz: Tuple[float, ...] = ()                    # clocks dvfs.predict analyses (() = its default)
    arch_clock_tags_hz: Tuple[Tuple[str, float], ...] = ()      # TileSight sm_clock_tags_hz measured with the
                                                                # calibration (dvfs.predict fills in missing ones)
    # MI210's target-effective clock difference occurs on VALU and memory roles too.
    # Lost cycles/s = constant + per-active-CU term + sum(event rate * lost cycles/event).
    # Neutral defaults preserve the H200 tensor-ratio and B6000 single-clock models.
    clock_loss_hz: float = 0.0
    clock_loss_per_sm_hz: float = 0.0
    clock_loss_per_event: Tuple[Tuple[str, float], ...] = ()
    clock_loss_data_factors: Tuple[Tuple[str, Tuple[Tuple[str, float], ...]], ...] = ()
    # Limits on two time scales (window.py). None: only the sustained limit p_set_w is known.
    p_fast_w: Optional[float] = None      # board power the controller allows from the first launch on
    window_s: Optional[float] = None      # time over which the average board power is held at p_set_w
    p_idle_w: Optional[float] = None      # board power between launches

    # ------------------------------------------------------------------ operating state
    def temperature(self, temp_c: Optional[float] = None) -> float:
        return self.default_temp_c if temp_c is None or not math.isfinite(temp_c) else float(temp_c)

    def rel_state(self, temp_c: Optional[float] = None) -> float:
        return 1.0 if self.rel_below_c is not None and self.temperature(temp_c) < self.rel_below_c else 0.0

    def ceiling_hz(self, temp_c: Optional[float] = None) -> float:
        if self.rel_state(temp_c) and self.f_max_rel_hz:
            return self.f_max_rel_hz
        return self.f_max_hz

    def uncapped(self) -> "PowerModel":
        """Copy without power limits: solve() returns the highest clock of the operating state."""
        return dataclasses.replace(self, p_set_w=math.inf, die_limit_w=None)

    def with_limit(self, watts: float) -> "PowerModel":
        """Copy with another board power limit for sustained load. The controller holds the same share of the limit."""
        if not watts > 0:
            raise ValueError("the power limit must be positive, got %r" % watts)
        return dataclasses.replace(self, p_limit_w=float(watts), p_set_w=self.p_set_w * watts / self.p_limit_w)

    def short_window(self) -> "PowerModel":
        """Copy with the short-window limit only: the clock of the first launches after idle."""
        if self.p_fast_w is None:
            raise ValueError("calibration %s has no short-window limit" % (self.name or self.arch))
        return dataclasses.replace(self, p_set_w=self.p_fast_w, die_limit_w=None)

    def with_temperature(self, temp_c: Optional[float]) -> "PowerModel":
        """Copy whose default chip temperature (leakage and operating state when no temperature is passed) is
        temp_c; unchanged for None or NaN."""
        if temp_c is None or not math.isfinite(temp_c):
            return self
        return dataclasses.replace(self, default_temp_c=float(temp_c))

    # ------------------------------------------------------------------ evaluation
    def data_factor(self, data: str, cls: str) -> float:
        """Energy multiplier of event class ``cls`` for operand data class ``data``: the factor of the class itself,
        else of its group (activity.EVENT_GROUP); 1 for the reference data or when not calibrated.  A data class
        ``<d>_fp16`` (fp16 operands) falls back to ``<d>`` for what it was not calibrated for."""
        group = EVENT_GROUP.get(cls, cls)
        tables = dict(self.data_factors)
        data = canonical_data(data)
        for name in (data, data[:-5] if data.endswith("_fp16") else None):
            table = dict(tables.get(name, ())) if name else {}
            if cls in table:
                return table[cls]
            if group in table:
                return table[group]
        return 1.0

    def padding_factor(self, pad: str, data: str, cls: str) -> float:
        """Energy multiplier of tile-padding work "<cls>@pad_m" / "@pad_n" (one operand zero, the other the kernel's
        data; activity.py "Tile padding"): the factor of the data class ``pad`` (calibrated with reference data on
        the other operand, pad_bench.py), moved between the zero-data factor and the kernel data's factor in
        proportion: d = d_zero + (d_pad - d_zero) (d_data - d_zero) / (1 - d_zero), unless a table "<pad>_<data>"
        was measured for the data class.  Without a ``pad`` table the padding is charged at the zero-data factor (the
        2026-10-12 calibration)."""
        d_zero = self.data_factor("zero", cls)
        tables = dict(self.data_factors)
        if "%s_%s" % (pad, canonical_data(data)) in tables:     # measured with this data class on the other operand
            return self.data_factor("%s_%s" % (pad, canonical_data(data)), cls)
        if pad not in tables:
            return d_zero
        d_pad, d_data = self.data_factor(pad, cls), self.data_factor(data, cls)
        return d_zero + (d_pad - d_zero) * (d_data - d_zero) / (1.0 - d_zero) if d_zero < 1.0 else d_data

    def rho(self, f_t: float) -> float:
        return _interp(self.tensor_clock_ratio, f_t) if self.tensor_clock_ratio else 1.0

    def f_eff(self, activity: Activity, f_t: float) -> float:
        if self.has_activity_clock_loss:
            return max(1.0, f_t - self.clock_loss(activity))
        return f_t * (self.rho(f_t) if activity.tensor_flops > 0 else 1.0)

    @property
    def has_activity_clock_loss(self) -> bool:
        return bool(self.clock_loss_hz or self.clock_loss_per_sm_hz or self.clock_loss_per_event)

    def clock_loss(self, activity: Activity) -> float:
        """Target minus effective Hz at this activity's effective-clock event rates."""
        factors = dict(dict(self.clock_loss_data_factors).get(canonical_data(activity.data), ()))
        coefficients = dict(self.clock_loss_per_event)
        loss = self.clock_loss_hz + activity.active_sms * self.clock_loss_per_sm_hz
        loss += sum(coefficients.get(k, 0.0) * factors.get(k, 1.0) * r for k,r in activity.rates().items())
        return loss

    def effective_activity(self, activity_at: Callable[[float], Activity], f_target_hz: float,
                           tol_hz: float = 1e5) -> Tuple[float, Activity]:
        """Resolve f_eff + lost_cycles(activity(f_eff)) = f_target.

        This inner solve keeps clock-free memory service in the performance model;
        assuming all event rates scale linearly with f would be wrong for HBM-bound kernels.
        """
        if not self.has_activity_clock_loss:
            probe = activity_at(f_target_hz)
            f = self.f_eff(probe, f_target_hz)
            return f, activity_at(f) if f != f_target_hz else probe
        if self.tensor_clock_ratio:
            raise ValueError("activity clock loss and tensor clock ratio cannot be combined")
        lo, hi = 1.0, f_target_hz
        for _ in range(50):
            mid = (lo + hi) / 2
            a = activity_at(mid)
            if mid + self.clock_loss(a) > f_target_hz:
                hi = mid
            else:
                lo = mid
            if hi-lo <= tol_hz:
                break
        f = (lo+hi)/2
        return f, activity_at(f)

    def power(self, activity: Activity, f_t: float, f_eff: Optional[float] = None,
              temp_c: Optional[float] = None) -> PowerBreakdown:
        """Average power of back-to-back launches of ``activity`` (its counts over its duration) at target clock f_t;
        idle gaps between launches draw the static power and the chip clock trees only."""
        f_eff = self.f_eff(activity, f_t) if f_eff is None else f_eff
        t = self.temperature(temp_c)
        rel = self.rel_state(t)
        v = self.vf(f_t) + self.rel_v_offset * rel
        rates = activity.rates()
        e_die, e_mem = dict(self.e_die_j), dict(self.e_mem_j)
        busy = activity.duration_s / (activity.duration_s + activity.gap_s) if activity.gap_s > 0 else 1.0
        die = []
        blind = 0.0
        for c, r in sorted(rates.items()):
            base, _, forced = c.partition("@")          # "<class>@zero": the class's energy at the zero-data factor
            if base not in e_die:
                continue
            ref = v * v * e_die[base] * r
            d = self.padding_factor(forced, activity.data, base) if forced in PADDING_CLASSES else \
                self.data_factor(forced or activity.data, base)
            die.append((c, busy * ref * d * self.kernel_dyn_scale))
            if EVENT_GROUP.get(base) == "tensor":
                blind += busy * ref * (1.0 - d)
        cyc = busy * v * v * self.e_cycle_j * activity.active_sms * f_eff * self.kernel_dyn_scale
        chip = v * v * f_eff * self.c_chip_j
        leak = (self.p_leak_w * (1.0 + self.leak_temp_per_c * (t - self.t_ref_c))
                + self.leak_temp_w_per_c * (t - self.t_ref_c)) * v ** self.leak_exp
        static = self.die_static_w + leak
        die_total = static + chip + cyc + sum(w for _c, w in die)
        rr, rw = rates.get("mem_read_byte", 0.0), rates.get("mem_write_byte", 0.0)
        mem = tuple((c, busy * e_mem[c] * r * self.data_factor(activity.data, c)) for c, r in sorted(rates.items())
                    if c in e_mem)
        act = busy * self.mem_act_w * (1.0 - math.exp(-(rr + rw) / self.mem_act_r0)) if self.mem_act_r0 > 0 else 0.0
        mem = mem + (("hbm_activation", act),)
        mem_total = self.mem_static_w + self.mem_die_coupling * die_total + sum(w for _c, w in mem)
        endpoint_w = 0.0
        if activity.endpoint_j:
            elapsed = activity.duration_s + activity.gap_s
            if (not math.isfinite(activity.endpoint_j) or activity.endpoint_j < 0
                    or not math.isfinite(elapsed) or elapsed <= 0):
                raise ValueError("invalid endpoint energy or duration")
            endpoint_w = activity.endpoint_j / elapsed
        return PowerBreakdown(f_t, f_eff, v, static, cyc, tuple(die), mem, busy, die_total, mem_total,
                              die_total + mem_total + endpoint_w, die_total + self.die_limit_tensor_data_blind * blind,
                              leak_w=leak, chip_cycle_w=chip, temp_c=t, rel=rel, endpoint_w=endpoint_w)

    def over_limit(self, p: PowerBreakdown) -> Optional[str]:
        if p.total_w > self.p_set_w:
            return "board"
        if self.die_limit_w is not None and p.die_estimate_w > self.die_limit_w:
            return "die_estimate"
        return None

    # ------------------------------------------------------------------ the controller
    def solve(self, activity_at: Callable[[float], Activity], temp_c: Optional[float] = None,
              tol_hz: float = 1e6, max_iter: int = 40) -> ClockSolution:
        """Clock of back-to-back launches under the power cap at chip temperature temp_c.  ``activity_at(f_eff)``
        returns the launch's Activity when the SM runs at effective clock f_eff (the performance model at that
        clock).  Bisection on f_t between f_min and the load ceiling of the operating state."""
        t = self.temperature(temp_c)

        def at(f_t: float):
            f_e, a = self.effective_activity(activity_at, f_t)
            return a, self.power(a, f_t, f_e, t)

        f_top = self.ceiling_hz(t)
        a_hi, p_hi = at(f_top)
        if self.over_limit(p_hi) is None:
            return ClockSolution(f_top, p_hi.f_eff_hz, p_hi, "f_max", a_hi, 1, t)
        lo, hi = self.f_min_hz, f_top
        a_lo, p_lo = at(lo)
        if self.over_limit(p_lo) is not None:
            return ClockSolution(lo, p_lo.f_eff_hz, p_lo, "f_min", a_lo, 2, t)
        it, best, why = 2, (lo, a_lo, p_lo), self.over_limit(p_hi)
        while hi - lo > tol_hz and it < max_iter:
            mid = 0.5 * (lo + hi)
            a, p = at(mid)
            it += 1
            reason = self.over_limit(p)
            if reason is not None:
                hi, why = mid, reason
            else:
                lo, best = mid, (mid, a, p)
        f_t, a, p = best
        return ClockSolution(f_t, p.f_eff_hz, p, why, a, it, t)

    def solve_thermal(self, activity_at: Callable[[float], Activity], iters: int = 6,
                      tol_c: float = 0.2) -> ClockSolution:
        """``solve`` at the temperature the kernel itself settles at under the calibration protocol,
        T = thermal_t0_c + thermal_r_c_per_w P(f*): fixed point over T, starting at t_ref_c."""
        if self.thermal_t0_c is None or self.thermal_r_c_per_w is None:
            raise ValueError("calibration %s has no thermal model (thermal_t0_c, thermal_r_c_per_w)" % self.name)
        t = self.t_ref_c
        for _ in range(iters):
            sol = self.solve(activity_at, t)
            t_new = self.thermal_t0_c + self.thermal_r_c_per_w * sol.power.total_w
            converged = abs(t_new - t) < tol_c
            t = t_new
            if converged:
                break
        return self.solve(activity_at, t)

    # ------------------------------------------------------------------ persistence
    def to_dict(self) -> Dict[str, Any]:
        d = {
            "arch": self.arch, "f_max_hz": self.f_max_hz, "f_min_hz": self.f_min_hz, "p_limit_w": self.p_limit_w,
            "p_set_w": self.p_set_w, "die_limit_w": self.die_limit_w,
            "die_limit_tensor_data_blind": self.die_limit_tensor_data_blind, "die_static_w": self.die_static_w,
            "p_leak_w": self.p_leak_w, "leak_exp": self.leak_exp, "leak_temp_per_c": self.leak_temp_per_c,
            "t_ref_c": self.t_ref_c, "vf_knots": [list(k) for k in self.vf.knots], "e_cycle_j": self.e_cycle_j,
            "e_die_j": dict(self.e_die_j), "mem_static_w": self.mem_static_w, "mem_die_coupling": self.mem_die_coupling,
            "e_mem_j": dict(self.e_mem_j), "mem_act_w": self.mem_act_w, "mem_act_r0": self.mem_act_r0,
            "tensor_clock_ratio_knots": [list(k) for k in self.tensor_clock_ratio],
            "data_factors": {d: dict(t) for d, t in self.data_factors},
            "default_temp_c": self.default_temp_c, "provenance": dict(self.provenance),
        }
        # the terms only some machines use: written when they differ from the neutral default
        for f in ("name", "event_set", "activity_options", "c_chip_j", "leak_temp_w_per_c", "kernel_dyn_scale", "rel_v_offset",
                  "rel_below_c", "f_max_rel_hz", "thermal_t0_c", "thermal_r_c_per_w", "predict_grid_ghz",
                  "arch_clock_tags_hz", "clock_loss_hz", "clock_loss_per_sm_hz", "clock_loss_per_event",
                  "clock_loss_data_factors", "p_fast_w", "window_s", "p_idle_w"):
            v = getattr(self, f)
            if v != _DEFAULTS[f]:
                if f == "clock_loss_data_factors":
                    d[f] = {k: dict(t) for k,t in v}
                    continue
                d[f] = dict(v) if f in ("activity_options", "arch_clock_tags_hz", "clock_loss_per_event") else \
                    list(v) if f == "predict_grid_ghz" else v
        return d

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "PowerModel":
        if "e_core" in d:
            return _from_board_model_dict(d)
        return cls(
            arch=d["arch"], f_max_hz=float(d["f_max_hz"]), f_min_hz=float(d["f_min_hz"]),
            p_limit_w=float(d["p_limit_w"]), p_set_w=float(d["p_set_w"]), die_limit_w=_opt_float(d["die_limit_w"]),
            die_limit_tensor_data_blind=float(d["die_limit_tensor_data_blind"]),
            die_static_w=float(d["die_static_w"]), p_leak_w=float(d["p_leak_w"]), leak_exp=float(d["leak_exp"]),
            leak_temp_per_c=float(d["leak_temp_per_c"]), t_ref_c=float(d["t_ref_c"]),
            vf=VFCurve(tuple(tuple(map(float, k)) for k in d["vf_knots"])), e_cycle_j=float(d["e_cycle_j"]),
            e_die_j=tuple(sorted((k, float(v)) for k, v in d["e_die_j"].items())),
            mem_static_w=float(d["mem_static_w"]), mem_die_coupling=float(d["mem_die_coupling"]),
            e_mem_j=tuple(sorted((k, float(v)) for k, v in d["e_mem_j"].items())),
            mem_act_w=float(d["mem_act_w"]), mem_act_r0=float(d["mem_act_r0"]),
            tensor_clock_ratio=tuple(tuple(map(float, k)) for k in d.get("tensor_clock_ratio_knots") or ()),
            data_factors=_data_tables(d.get("data_factors")),
            default_temp_c=float(d.get("default_temp_c", 60.0)),
            provenance=tuple(sorted((d.get("provenance") or {}).items())),
            name=d.get("name", ""), event_set=d.get("event_set", "h200"),
            activity_options=tuple(sorted((d.get("activity_options") or {}).items())),
            c_chip_j=float(d.get("c_chip_j", 0.0)), leak_temp_w_per_c=float(d.get("leak_temp_w_per_c", 0.0)),
            kernel_dyn_scale=float(d.get("kernel_dyn_scale", 1.0)),
            rel_v_offset=float(d.get("rel_v_offset", 0.0)), rel_below_c=_opt_float(d.get("rel_below_c")),
            f_max_rel_hz=_opt_float(d.get("f_max_rel_hz")), thermal_t0_c=_opt_float(d.get("thermal_t0_c")),
            thermal_r_c_per_w=_opt_float(d.get("thermal_r_c_per_w")),
            predict_grid_ghz=tuple(float(x) for x in d.get("predict_grid_ghz") or ()),
            arch_clock_tags_hz=tuple(sorted((k, float(v)) for k, v in (d.get("arch_clock_tags_hz") or {}).items())),
            clock_loss_hz=float(d.get("clock_loss_hz", 0.0)),
            clock_loss_per_sm_hz=float(d.get("clock_loss_per_sm_hz", 0.0)),
            clock_loss_per_event=tuple(sorted((k, float(v)) for k,v in (d.get("clock_loss_per_event") or {}).items())),
            clock_loss_data_factors=_data_tables(d.get("clock_loss_data_factors")),
            p_fast_w=_opt_float(d.get("p_fast_w")), window_s=_opt_float(d.get("window_s")), p_idle_w=_opt_float(d.get("p_idle_w")),
        )

    def save(self, path: str) -> None:
        with open(path, "w") as fh:
            json.dump(self.to_dict(), fh, indent=1, sort_keys=True)
            fh.write("\n")

    @classmethod
    def load(cls, arch_or_path: str) -> "PowerModel":
        path = arch_or_path if arch_or_path.endswith(".json") else os.path.join(CALIB_DIR, arch_or_path + ".json")
        with open(path) as fh:
            return cls.from_dict(json.load(fh))


_DEFAULTS = {f.name: (f.default if f.default is not dataclasses.MISSING else None)
             for f in dataclasses.fields(PowerModel)}


def _data_tables(tables: Optional[Dict[str, Dict[str, float]]]):
    return tuple(sorted((canonical_data(k), tuple(sorted((g, float(x)) for g, x in t.items())))
                        for k, t in (tables or {}).items()))


def board_model(name: str, *, p_cap_w: float, eta: float, f_ref_hz: float, f_ceiling_hz: float, p_const_w: float,
                p_leak_w: float, k_temp_w_per_c: float, t_ref_c: float, c_chip: float, c_sm: float,
                e_core: Dict[str, float], e_mem: Dict[str, float], vf_slope: float, rel_offset: float = 0.0,
                pattern_scale: Optional[Dict[str, Dict[str, float]]] = None, f_min_hz: float = 0.3e9,
                f_ceiling_rel_hz: Optional[float] = None, t_rel_c: Optional[float] = None,
                thermal_t0_c: Optional[float] = None, thermal_r_c_per_w: Optional[float] = None,
                event_set: str = "b6000", activity_options: Optional[Dict[str, Any]] = None,
                predict_grid_ghz: Tuple[float, ...] = (), arch_clock_tags_hz: Optional[Dict[str, float]] = None,
                provenance: Optional[Dict[str, Any]] = None) -> PowerModel:
    """PowerModel of the board-level fit (B6000):

        P = P_const + (P_leak + k_T (T - T_ref)) v + v^2 f (c_chip + c_sm n_sm) + v^2 sum_u e_u r_u + sum_m e_m r_m,
        v = 1 - s (f_ref - f) / f_ref + dv_rel rel

    i.e. one static term, leakage linear in v, no memory-rail split, no limiter B, rho = 1; limiter A at eta P_cap."""
    arch = name.split("_gpu")[0]
    if activity_options is None:
        activity_options = {"smem_fill": "l2"} if "l2cp_byte" in e_core else {}
    return PowerModel(
        arch=arch, f_max_hz=float(f_ceiling_hz), f_min_hz=float(f_min_hz), p_limit_w=float(p_cap_w),
        p_set_w=eta * p_cap_w, die_limit_w=None, die_limit_tensor_data_blind=0.0, die_static_w=float(p_const_w),
        p_leak_w=float(p_leak_w), leak_exp=1.0, leak_temp_per_c=0.0, t_ref_c=float(t_ref_c),
        vf=VFCurve(((0.0, 1.0 - vf_slope), (float(f_ref_hz), 1.0), (2.0 * f_ref_hz, 1.0 + vf_slope))),  # one line
        e_cycle_j=float(c_sm),
        e_die_j=tuple(sorted((k, float(v)) for k, v in e_core.items())), mem_static_w=0.0, mem_die_coupling=0.0,
        e_mem_j=tuple(sorted((k, float(v)) for k, v in e_mem.items())), mem_act_w=0.0, mem_act_r0=0.0,
        tensor_clock_ratio=(), data_factors=_data_tables(pattern_scale), default_temp_c=float(t_ref_c),
        provenance=tuple(sorted((provenance or {}).items())), name=name, event_set=event_set,
        activity_options=tuple(sorted(activity_options.items())), c_chip_j=float(c_chip),
        leak_temp_w_per_c=float(k_temp_w_per_c), rel_v_offset=float(rel_offset),
        rel_below_c=_opt_float(t_rel_c), f_max_rel_hz=_opt_float(f_ceiling_rel_hz),
        thermal_t0_c=_opt_float(thermal_t0_c), thermal_r_c_per_w=_opt_float(thermal_r_c_per_w),
        predict_grid_ghz=tuple(predict_grid_ghz),
        arch_clock_tags_hz=tuple(sorted((k, float(v)) for k, v in (arch_clock_tags_hz or {}).items())))


def _from_board_model_dict(d: Dict[str, Any]) -> PowerModel:
    """The JSON the board-level fit wrote before the two calibrations shared one model 
    power_model_*.json up to 2026-10-11): same parameters, older names."""
    vf = d["vf"]
    if vf.get("f_knee"):
        raise ValueError("board-model JSON with a V-F knee is not supported")
    return board_model(
        d["name"], p_cap_w=d["p_cap_w"], eta=d["eta"], f_ref_hz=vf["f_ref"], f_ceiling_hz=d["f_ceiling_hz"],
        p_const_w=d["p_const_w"], p_leak_w=d["p_leak_w"], k_temp_w_per_c=d.get("k_temp_w_per_c", 0.0),
        t_ref_c=d.get("t_ref_c", 50.0), c_chip=d["c_chip"], c_sm=d["c_sm"], e_core=d["e_core"], e_mem=d["e_mem"],
        vf_slope=vf["slope"], rel_offset=vf.get("rel_offset", 0.0), pattern_scale=d.get("pattern_scale"),
        f_min_hz=d.get("f_min_hz", 0.3e9), f_ceiling_rel_hz=d.get("f_ceiling_rel_hz"), t_rel_c=d.get("t_rel_c"),
        thermal_t0_c=d.get("thermal_t0_c"), thermal_r_c_per_w=d.get("thermal_r_c_per_w"),
        provenance=d.get("provenance"))


def mape(pairs):
    pairs = [(p, m) for p, m in pairs if m]
    return 100.0 * sum(abs(p / m - 1.0) for p, m in pairs) / max(1, len(pairs)) if pairs else math.nan
