"""Fit the power model of refined/model/tilesight/power/model.py to the runs of run_powerbench.py.

usage: python fit_powerbench.py {h200|b200} <sweep>.jsonl ... --split level_split.json --out <calib json> --report <md>

Model (every coefficient non-negative and physical):
  memory rail (NVML power scope 2):
      P_mem = m0 + kappa P_die + d_hbm (e_read r_read + e_write r_write) + e_act (1 - exp(-(r_read + r_write) / R0))
      e_act: HBM link/PHY activation, saturating in bandwidth; kappa: die power seen on this rail
  die (board - memory):
      P_die = c0 + L v^b (1 + lam (T - 50)) + v^2 (e_cycle N_sm f_eff + sum_c e_c d_{data, group(c)} r_c)
      v(f_t) = 1 - a (1 - f_t / f_max) above the knee f_k, flat below it; f_t = f_eff / rho (tensor rows) or f_eff
  operand data factors d: one per (data class, group) with groups tensor (tensor FLOPs and their SMEM operand
      bytes), fma, smem, mem_path (TMA / LSU / store bytes), hbm; reference data = 1: gaussian bf16 for tensor,
      gaussian fp32 for fma, random bits for memory. Alternating least squares with the energies.
  data factors are estimated only on the rows each group dominates (tensor: tensor kernels without loaders; mem_path / hbm:
      gld, tma, gst, gcopy; fma: ffma, fadd, fmnmx, f2fp, sfu; smem: lds, sts), so a factor never absorbs the
      residual of another group.
  controller (SW power cap), two limiters:
      A  P_board <= p_set: the median board power of the capped rows at the board limit (H200: >= 675 W, B200: >= 950 W)
      B  P_die + alpha sum_{c in tensor} v^2 e_c (1 - d_{data, tensor}) r_c <= die_limit: least squares over the
         rows capped below the board limit (low-entropy operands)
Rows left out of the energy fit: tensor duty-cycle rows (gap > 0: restarting the tensor pipe slows the clock by a
mechanism outside the steady model), 'spin' rows and CUDA-core rows with spin gaps (no TileSight class).
"""
import argparse, json, math, os, sys
from collections import defaultdict

import numpy as np
from scipy.optimize import minimize, nnls

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..", "..", "refined", "model")]
import plans_b200, plans_h200  # noqa: E402
from level_split import lookup  # noqa: E402
from tilesight.power.activity import EVENT_GROUP  # noqa: E402

TC = plans_b200.TC
TENSOR = dict(h200=plans_h200.KIND, b200=TC)
# f_max: highest clock. capped_w: runs above this power are at the board limit. cap_weight: weight of the runs at the power limit in the fit.
# lams: leakage temperature coefficients to search (1/C)
CHIP = dict(h200=dict(f_max=1980e6, p_limit=700.0, capped_w=675.0, cap_weight=1.0, lams=(0.02,)),
            b200=dict(f_max=1965e6, p_limit=1000.0, capped_w=950.0, cap_weight=3.0, lams=(0.02,)))
T_REF = 50.0
DIE = ["tensor_f16h_flop", "tensor_f16_flop", "tensor_bf16_flop", "tensor_fp8_flop", "mma_operand_byte", "fma_lane", "alu_lane", "sfu_op", "smem_read_byte",
       "smem_write_byte", "tma_l15_byte", "tma_l2_byte", "tma_dram_byte", "lsu_l15_byte", "lsu_l2_byte", "lsu_dram_byte",
       "store_byte"]
GROUP_REF = {"tensor": "gaussian", "fma": "gaussian", "smem": "randbits", "mem_path": "randbits", "hbm": "randbits"}


# ------------------------------------------------------------------ rows
def data_class(gpu, r, group):
    """Data class of run r for a group. The tensor cores see bf16 (H200) or fp16 (B200) operands, other types get a suffix."""
    p, kind = r["pattern"], r["kind"]
    if gpu == "h200":
        return p + "_fp16" if group == "tensor" and kind == "wgmma_f16" else p
    if group in ("mem_path", "hbm") and kind not in TC:         # B200 memory kernels: fp16 data is the reference, bf16 gets the suffix
        if p.endswith("_fp16"):
            return p[:-5]
        if p.startswith(("gaussian", "smallint", "uniform", "sparse")):
            return p + "_bf16"
    return p


def row_events(gpu, r, split):
    ev = defaultdict(float)
    kind = r["kind"]
    tensor = kind in TENSOR[gpu]
    for k, v in r["rates"].items():
        if k == "fp16_tensor_flops":
            ev["tensor_f16h_flop" if TC[kind][1] else "tensor_f16_flop"] += v
        elif k == "bf16_tensor_flops":
            ev["tensor_bf16_flop"] += v
        elif k == "fp8_tensor_flops":
            ev["tensor_fp8_flop"] += v
        elif k == "smem_read_bytes":
            ev["mma_operand_byte" if tensor else "smem_read_byte"] += v
        elif k == "fp32_flops":
            ev["fma_lane"] += v / 2.0 if kind == "ffma" else v      # sfu kernel: one FADD lane op per ex2
        elif k == "sfu_ops":
            ev["sfu_op"] += v
        elif k in ("fadd_lanes", "fmul_lanes"):
            ev["fma_lane"] += v
        elif k in ("alu_lanes", "unpack_lanes"):
            ev["alu_lane"] += v
        elif k == "smem_write_bytes" and kind == "sts":     # TMA fills are inside the tma_* classes
            ev["smem_write_byte"] += v
        elif k.startswith("gld_bytes@") or k.startswith("tma_bytes@"):
            path = "lsu" if k.startswith("gld") else "tma"
            ws = int(k.split("@")[1])
            if gpu == "h200":
                table = "wgmma_loader" if tensor and path == "lsu" else path
            else:
                table = "tc_loader" if tensor else "tma_bcast" if path == "tma" and r.get("gap2", 0) > 0 else path
            fr = lookup(split, table, ws, r["n_sm"])
            for lvl in ("l15", "l2", "dram"):
                ev["%s_%s_byte" % (path, lvl)] += v * fr[lvl]
            ev["mem_read_byte"] += v * fr["dram"]
        elif k == "dram_write_bytes":
            ev["store_byte"] += v
            ev["mem_write_byte"] += v
        elif k == "dram_read_bytes":                                 # gcopy reads (ld.global.cs)
            ev["lsu_dram_byte"] += v
            ev["mem_read_byte"] += v
    return dict(ev)


def load(paths):
    rows = []
    for p in paths:
        for line in open(p):
            r = json.loads(line)
            if r.get("kind") in (None, "idle") or r.get("f_mhz") is None or r.get("p_board_w") is None:
                continue
            rows.append(r)
    return rows


class Row:
    def __init__(self, gpu, r, split):
        f_max = CHIP[gpu]["f_max"]
        self.r, self.tensor = r, r["kind"] in TENSOR[gpu]
        self.kind, self.n_sm = r["kind"], r["n_sm"]
        self.ev = row_events(gpu, r, split)
        self.data = {g: data_class(gpu, r, g) for g in GROUP_REF}
        self.f_eff = r["f_mhz"] * 1e6
        nv = r.get("sm_mhz_nvml_mean") or r.get("sm_mhz_nvml")
        # target clock = what the controller set (NVML); the effective clock is lower for tensor work
        self.f_t = min(f_max, max(self.f_eff, nv * 1e6)) if nv else self.f_eff
        self.rho = self.f_eff / self.f_t
        self.T = r["t_gpu_c"] if r.get("t_gpu_c") is not None else T_REF
        self.p = r["p_board_w"]
        self.p_mem = r.get("p_mem_w")
        self.capped = (r.get("cap_frac") or 0) > 0.3
        gap = r.get("gap", 0) > 0
        self.excluded = "tensor_duty_cycle" if self.tensor and gap else "spin" if r["kind"] == "spin" or gap else None

    def key(self, cls):
        g = EVENT_GROUP[cls]
        return (self.data[g], g)


class VF:
    """Normalised voltage of the target clock: v = 1 - a u - c u^2 with u = 1 - max(f, f_floor) / f_max
    (convex: the voltage falls fastest near f_max and is flat below f_floor, the Vmin floor)."""

    def __init__(self, a, c, f_floor, f_max):
        self.f_max, self.knots_hz = f_max, (0.7e9, 0.9e9, 1.1e9, 1.3e9, 1.5e9, 1.7e9, 1.85e9, f_max)       # where the curve is tabulated
        self.a, self.c, self.f_floor = abs(a), abs(c), min(max(f_floor, 0.5e9), 1.6e9)

    def __call__(self, f):
        u = 1.0 - max(f, self.f_floor) / self.f_max
        return 1.0 - self.a * u - self.c * u * u

    @property
    def v(self):
        return [self(k) for k in self.knots_hz]


# ------------------------------------------------------------------ memory rail
def mem_cols(x, d, R0):
    rr, rw = x.ev.get("mem_read_byte", 0.0), x.ev.get("mem_write_byte", 0.0)
    return [1.0, x.p - x.p_mem, d * rr * 1e-12, d * rw * 1e-12, 1.0 - math.exp(-(rr + rw) / R0)]


def fit_memory_b200(rows):
    """Reference data first: the energies (m0, kappa, read / write pJ/B,
    activation) from the rows with reference memory data (random bits) or no DRAM traffic, then one factor per
    other data class with the energies fixed (the alternating fit of the H200 drifts on the B200)."""
    usable = [x for x in rows if x.p_mem is not None and x.excluded is None]
    ref = [x for x in usable if x.data["hbm"] == GROUP_REF["hbm"] or
           x.ev.get("mem_read_byte", 0.0) + x.ev.get("mem_write_byte", 0.0) < 1e9]
    best = None
    for R0 in (0.25e12, 0.5e12, 1.0e12, 1.5e12, 2.0e12, 3.0e12, 4.0e12):
        X = np.array([mem_cols(x, 1.0, R0) for x in ref])
        y = np.array([x.p_mem for x in ref])
        w = 1.0 / y
        coef, _ = nnls(X * w[:, None], y * w)
        res = (X @ coef - y) / y
        if best is None or res @ res < best[0]:
            best = (float(res @ res), R0, coef)
    _, R0, c = best
    by = defaultdict(lambda: [0.0, 0.0])
    for x in usable:
        if x.data["hbm"] == GROUP_REF["hbm"]:
            continue
        cols = mem_cols(x, 1.0, R0)
        part = c[2] * cols[2] + c[3] * cols[3]
        if part < 15.0:
            continue
        rest = c[0] + c[1] * cols[1] + c[4] * cols[4]
        by[x.data["hbm"]][0] += part * (x.p_mem - rest) / x.p_mem ** 2
        by[x.data["hbm"]][1] += part * part / x.p_mem ** 2
    fac = {k: max(0.0, n / d) for k, (n, d) in by.items() if d > 0}
    return dict(m0=c[0], kappa=c[1], e_read=c[2] * 1e-12, e_write=c[3] * 1e-12, e_act=c[4], R0=R0), fac


def fit_memory_h200(rows):
    """The energies and the data factors in turn, five times."""
    usable = [x for x in rows if x.p_mem is not None and x.excluded is None]
    best = None
    for R0 in (0.5e12, 1.0e12, 1.5e12, 2.0e12, 3.0e12, 4.0e12):
        fac = {}
        for _ in range(5):
            X = np.array([mem_cols(x, fac.get(x.data["hbm"], 1.0), R0) for x in usable])
            y = np.array([x.p_mem for x in usable])
            w = 1.0 / y
            coef, _ = nnls(X * w[:, None], y * w)
            by = defaultdict(lambda: [0.0, 0.0])
            for x in usable:
                if x.data["hbm"] == GROUP_REF["hbm"]:
                    continue
                cols = mem_cols(x, 1.0, R0)
                part = coef[2] * cols[2] + coef[3] * cols[3]
                if part < 15.0:
                    continue
                rest = coef[0] + coef[1] * cols[1] + coef[4] * cols[4]
                by[x.data["hbm"]][0] += part * (x.p_mem - rest) / x.p_mem ** 2
                by[x.data["hbm"]][1] += part * part / x.p_mem ** 2
            fac = {k: max(0.0, n / d) for k, (n, d) in by.items() if d > 0}
        X = np.array([mem_cols(x, fac.get(x.data["hbm"], 1.0), R0) for x in usable])
        y = np.array([x.p_mem for x in usable])
        res = (X @ coef - y) / y
        if best is None or res @ res < best[0]:
            best = (float(res @ res), R0, coef, fac)
    _, R0, c, fac = best
    return dict(m0=c[0], kappa=c[1], e_read=c[2] * 1e-12, e_write=c[3] * 1e-12, e_act=c[4], R0=R0), fac


def mem_model(m, fac, x, p_die):
    d = fac.get(x.data["hbm"], 1.0)
    rr, rw = x.ev.get("mem_read_byte", 0.0), x.ev.get("mem_write_byte", 0.0)
    return (m["m0"] + m["kappa"] * p_die + d * (m["e_read"] * rr + m["e_write"] * rw)
            + m["e_act"] * (1.0 - math.exp(-(rr + rw) / m["R0"])))


# ------------------------------------------------------------------ die
class DieFit:
    def __init__(self, classes, vf, b, lam, cap_weight):
        self.classes, self.vf, self.b, self.lam, self.cap_weight = classes, vf, b, lam, cap_weight

    def cols(self, x, fac):
        v = self.vf(x.f_t)
        c = [1.0, v ** self.b * (1.0 + self.lam * (x.T - T_REF)), v * v * x.n_sm * x.f_eff * 1e-9]
        for cls in self.classes:
            c.append(v * v * fac.get(x.key(cls), 1.0) * x.ev.get(cls, 0.0) * 1e-12)
        return c

    def solve(self, rows, iters=8):
        fac = {}
        y = np.array([x.p - x.p_mem for x in rows])
        w = np.array([(self.cap_weight if x.capped else 1.0) / x.p for x in rows])
        for _ in range(iters):
            X = np.array([self.cols(x, fac) for x in rows])
            coef, _ = nnls(X * w[:, None], y * w)
            fac = self.update(rows, coef, fac)
        X = np.array([self.cols(x, fac) for x in rows])
        coef, _ = nnls(X * w[:, None], y * w)
        res = (X @ coef - y) * w
        self.coef, self.fac, self.sse = coef, fac, float(res @ res)
        return self

    # rows that identify each group's data factor: the kernels whose power that group dominates
    PRIMARY = {"tensor": lambda x: x.tensor and not x.r.get("ws_bytes"),
               "mem_path": lambda x: x.kind in ("gld", "tma", "gst", "gcopy"),
               "fma": lambda x: x.kind in ("ffma", "fadd", "fmnmx", "f2fp", "sfu"),
               "smem": lambda x: x.kind in ("lds", "sts"),
               "hbm": lambda x: x.kind in ("gld", "tma", "gst", "gcopy")}

    def update(self, rows, coef, fac):
        acc = defaultdict(lambda: [0.0, 0.0])
        for x in rows:
            v = self.vf(x.f_t)
            base = coef[0] + coef[1] * v ** self.b * (1.0 + self.lam * (x.T - T_REF)) + coef[2] * v * v * x.n_sm * x.f_eff * 1e-9
            parts = defaultdict(float)
            for i, cls in enumerate(self.classes):
                e = coef[3 + i] * v * v * x.ev.get(cls, 0.0) * 1e-12
                k = x.key(cls)
                if k[0] == GROUP_REF[k[1]]:
                    base += e
                else:
                    parts[k] += e
            for k, part in parts.items():
                rest = base + sum(fac.get(k2, 1.0) * p2 for k2, p2 in parts.items() if k2 != k)
                if part < 1.0 or not self.PRIMARY[k[1]](x):
                    continue
                wgt = 1.0 / x.p ** 2
                acc[k][0] += wgt * part * (x.p - x.p_mem - rest)
                acc[k][1] += wgt * part * part
        out = dict(fac)
        for k, (n, d) in acc.items():
            if d > 0:
                out[k] = max(0.0, n / d)
        return out

    def power(self, x, fac_override=None):
        """(die power, tensor power the data factor removes) of row x at its (f_t, f_eff)."""
        fac = self.fac if fac_override is None else fac_override
        v = self.vf(x.f_t)
        c = self.coef
        p = c[0] + c[1] * v ** self.b * (1.0 + self.lam * (x.T - T_REF)) + c[2] * v * v * x.n_sm * x.f_eff * 1e-9
        removed = 0.0
        for i, cls in enumerate(self.classes):
            e = c[3 + i] * v * v * x.ev.get(cls, 0.0) * 1e-12
            d = fac.get(x.key(cls), 1.0)
            p += e * d
            if EVENT_GROUP[cls] == "tensor":
                removed += e * (1.0 - d)
        return p, removed


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("gpu", choices=sorted(CHIP)); ap.add_argument("results", nargs="+"); ap.add_argument("--split", required=True)
    ap.add_argument("--out"); ap.add_argument("--report", help="all runs with measured and modelled power and clock")
    args = ap.parse_args()
    calib, lines = fit(args.gpu, args.results, args.split)
    if args.out:
        open(args.out, "w").write(json.dumps(calib, indent=1, sort_keys=True) + "\n")
    if args.report:
        open(args.report, "w").write("\n".join(lines) + "\n")
    print("\n".join(lines[:45]))


def fit(gpu, results, split_path):
    """The calibration (a PowerModel dict) and the lines of the report."""
    chip = CHIP[gpu]
    f_max = chip["f_max"]
    split = json.load(open(split_path))
    raw = load(results)

    steady_t = [r for r in raw if r["kind"] in TENSOR[gpu] and r.get("gap", 0) == 0 and (r.get("cap_frac") or 0) < 0.05]
    ratios = np.array([r["f_mhz"] / (r.get("sm_mhz_nvml_mean") or r["sm_mhz_nvml"]) for r in steady_t])
    rho = float(np.median(ratios))
    rows = [Row(gpu, r, split) for r in raw]
    fit_rows = [x for x in rows if x.excluded is None and x.p_mem is not None]
    classes = [c for c in DIE if any(x.ev.get(c, 0.0) > 0 for x in fit_rows)]

    mem, fac_hbm = (fit_memory_h200 if gpu == "h200" else fit_memory_b200)(fit_rows)
    best = None
    for lam in chip["lams"]:
        for b in (1.0, 2.0, 3.0):
            for x0 in ((0.4, 0.5, 1.1e9), (0.8, 0.0, 1.0e9), (0.2, 1.5, 1.2e9)):
                fit_at = lambda p: DieFit(classes, VF(p[0], p[1], p[2] * 1e9, f_max), b, lam, chip["cap_weight"])
                fun = lambda p: fit_at(p).solve(fit_rows, iters=4).sse
                res = minimize(fun, [x0[0], x0[1], x0[2] / 1e9], method="Nelder-Mead",
                               options=dict(maxiter=300, xatol=1e-3, fatol=1e-7))
                d = fit_at(res.x).solve(fit_rows, iters=10)
                if best is None or d.sse < best.sse:
                    best = d
    die = best

    def board(x):
        pd, removed = die.power(x)
        return pd + mem_model(mem, fac_hbm, x, pd), removed

    fit_err = np.array([board(x)[0] / x.p - 1.0 for x in fit_rows])
    # limiter signature of every capped row: board limiter A dithers (its estimate is the measured power);
    # limiter B (an activity-based die-power estimate) holds one discrete clock
    capped = [x for x in rows if x.capped and x.excluded is None]
    rows_a = [x for x in capped if x.p >= chip["capped_w"]]
    p_set = float(np.median([x.p for x in rows_a]))
    spread = float(np.std([x.p for x in rows_a]))
    # B: capped well below the board limit without a DRAM stream, fitted only with >= 3 such rows
    rows_b = [x for x in capped if x.p < (chip["capped_w"] if gpu == "h200" else 0.95 * p_set) and x.ev.get("mem_read_byte", 0.0) + sum(
        v for c, v in x.ev.items() if EVENT_GROUP.get(c) == "mem_path") < 1e12]
    if len(rows_b) >= 3:
        # P_die(measured) + alpha (data-blind tensor power) = B_max, least squares over the B rows
        Ab = np.array([[1.0, -die.power(x)[1]] for x in rows_b])
        yb = np.array([x.p - x.p_mem for x in rows_b])
        (b_max, alpha), *_ = np.linalg.lstsq(Ab, yb, rcond=None)
        b_max, alpha = float(b_max), float(min(max(alpha, 0.0), 1.0))
        b_spread = float(np.std([x.p - x.p_mem + alpha * die.power(x)[1] for x in rows_b]))
    else:
        b_max, alpha, b_spread = float("inf"), 0.0, 0.0
    free = [x for x in rows if not x.capped and x.excluded is None and x.p_mem is not None]
    free_max = max(x.p - x.p_mem + alpha * die.power(x)[1] for x in free)

    # tensor clock ratio as a function of the target clock (piecewise linear in f_t, fitted on steady tensor rows)
    tens = sorted((x.f_t, x.rho) for x in rows if x.tensor and x.excluded is None)
    rho_knots = []
    for lo_f, hi_f in ((0.7e9, 1.0e9), (1.0e9, 1.3e9), (1.3e9, 1.6e9), (1.6e9, 1.9e9), (1.9e9, 2.0e9)):
        sel = [r_ for f_, r_ in tens if lo_f <= f_ < hi_f]
        if sel:
            rho_knots.append((float(np.median([f_ for f_, r_ in tens if lo_f <= f_ < hi_f])), float(np.median(sel))))

    def rho_of(f_t):
        ks = rho_knots
        if f_t <= ks[0][0]:
            return ks[0][1]
        for (f0_, r0_), (f1_, r1_) in zip(ks, ks[1:]):
            if f_t <= f1_:
                return r0_ + (r1_ - r0_) * (f_t - f0_) / (f1_ - f0_)
        return ks[-1][1]

    def solve(x):
        f0 = x.f_eff

        def over(f_t):
            """True when target clock f_t violates limiter A (board) or B (die estimate)."""
            y = Row(gpu, x.r, split)
            y.f_t = f_t
            y.f_eff = f_t * (rho_of(f_t) if x.tensor else 1.0)
            for c in list(y.ev):
                if EVENT_GROUP.get(c) in ("tensor", "fma") or c == "smem_read_byte":
                    y.ev[c] = x.ev[c] * y.f_eff / f0
            pd, removed = die.power(y)
            pb = pd + mem_model(mem, fac_hbm, y, pd)
            return pb > p_set or pd + alpha * removed > b_max

        r_of = rho_of if x.tensor else (lambda f_t: 1.0)
        if not over(f_max):
            return f_max * r_of(f_max)
        lo, hi = 0.5e9, f_max
        for _ in range(50):
            mid = 0.5 * (lo + hi)
            lo, hi = (lo, mid) if over(mid) else (mid, hi)
        return lo * r_of(lo)

    report = []
    for x in rows:
        pb, removed = board(x)
        report.append(dict(kind=x.kind, data=x.r["pattern"], n_sm=x.n_sm, gap=x.r.get("gap", 0), gap2=x.r.get("gap2", 0),
                           ws=x.r.get("ws_bytes", 0), loader=x.r.get("loader") or "", excluded=x.excluded or "",
                           capped=x.capped, f_meas=x.f_eff / 1e6,
                           f_nvml=x.r.get("sm_mhz_nvml_mean") or x.r.get("sm_mhz_nvml"), f_pred=solve(x) / 1e6,
                           p_meas=x.p, p_model=pb, p_ctrl=(x.p - (x.p_mem or 0)) + alpha * removed, p_mem=x.p_mem,
                           p_mem_model=mem_model(mem, fac_hbm, x, x.p - x.p_mem) if x.p_mem else None, t=x.T,
                           cap=x.r.get("cap_frac") or 0))

    def clock_stats(sel):
        e = np.array([q["f_pred"] / q["f_meas"] - 1 for q in sel])
        return (float(np.mean(np.abs(e)) * 100), float(np.max(np.abs(e)) * 100), len(e)) if len(e) else (None, None, 0)

    cap_fit = clock_stats([q for q in report if q["capped"] and not q["excluded"]])
    free_all = clock_stats([q for q in report if not q["capped"] and not q["excluded"]])

    data_factors = defaultdict(dict)
    for (dc, g), v in die.fac.items():
        data_factors[dc][g] = v
    for dc, v in fac_hbm.items():
        data_factors[dc]["hbm"] = v
    e_die = {c: die.coef[3 + i] * 1e-12 for i, c in enumerate(classes)}
    vf = die.vf
    knots = [[k, v] for k, v in zip(vf.knots_hz, vf.v)]
    calib = {
        "arch": "h200_sxm" if gpu == "h200" else "b200", "f_max_hz": f_max, "f_min_hz": 600e6, "p_limit_w": chip["p_limit"],
        "p_set_w": p_set, "die_limit_w": b_max if math.isfinite(b_max) else None, "die_limit_tensor_data_blind": alpha,
        "die_static_w": float(die.coef[0]), "p_leak_w": float(die.coef[1]), "leak_exp": die.b,
        "leak_temp_per_c": die.lam, "t_ref_c": T_REF, "vf_knots": knots,
        "e_cycle_j": float(die.coef[2] * 1e-9), "e_die_j": e_die,
        "mem_static_w": mem["m0"], "mem_die_coupling": mem["kappa"],
        "e_mem_j": {"mem_read_byte": mem["e_read"], "mem_write_byte": mem["e_write"]},
        "mem_act_w": mem["e_act"], "mem_act_r0": mem["R0"],
        "tensor_clock_ratio_knots": [list(k) for k in rho_knots],
        "data_factors": {k: v for k, v in sorted(data_factors.items())},
        "default_temp_c": 60.0,
        "provenance": {
            "fit": "micro_benchmark/power/fit_powerbench.py",
            "results": [os.path.basename(p) for p in results], "level_split": os.path.basename(split_path),
            "n_rows": len(rows), "n_fit_rows": len(fit_rows),
            "fit_board_power_mape_pct": float(np.mean(np.abs(fit_err)) * 100),
            "fit_board_power_max_err_pct": float(np.max(np.abs(fit_err)) * 100),
            "clock_mape_pct_capped_fit_rows": cap_fit[0], 
            "board_limit_rows": len(rows_a), "board_limit_spread_w": spread, "die_limit_rows": len(rows_b),
            "die_limit_spread_w": b_spread, "free_rows_max_die_estimate_w": free_max,
            "vf_params": {"a": vf.a, "c": vf.c, "f_floor_hz": vf.f_floor},
            "tensor_clock_ratio_rows": len(steady_t),
        },
    }
    if gpu == "b200":
        slope, start = np.polyfit([x.p for x in fit_rows], [x.T for x in fit_rows], 1)      # steady temperature of the chip, T = t0 + r P
        calib.update(event_set="b200", leak_temp_w_per_c=0.0, uncore_groups=[], default_temp_c=float(np.median([x.T for x in rows_a])),
                     thermal_t0_c=float(start), thermal_r_c_per_w=float(slope))
    # consistency: the saved model reproduces the fit's board power on every row
    from tilesight.power.model import PowerModel
    from tilesight.power.activity import Activity
    pm = PowerModel.from_dict(calib)
    worst = 0.0
    for x in rows[:400]:
        a = Activity(duration_s=1.0, sm_clock_hz=x.f_eff, active_sms=x.n_sm, events=tuple(x.ev.items()),
                     data=x.data["tensor"] if x.tensor else x.data["mem_path"])
        if x.tensor and x.data["tensor"] != x.data["mem_path"] and any(EVENT_GROUP[c] == "mem_path" for c in x.ev):
            continue   # rows whose tensor and memory data classes differ (fp16 tensor rows with loaders)
        if any(EVENT_GROUP[c] == "fma" for c in x.ev) and x.data["fma"] != a.data:
            continue
        pb = pm.power(a, x.f_t, x.f_eff, x.T).total_w
        worst = max(worst, abs(pb / board(x)[0] - 1.0))
    calib["provenance"]["model_vs_fit_max_rel_diff"] = worst
    L = ["# Power model of the %s" % gpu.upper(), ""]
    L.append("- rows: %d (%d in the energy fit); tensor clock ratio rho = %.4f (median of %d steady tensor rows, %.4f-%.4f)"
             % (len(rows), len(fit_rows), rho, len(steady_t), ratios.min(), ratios.max()))
    L.append("- board power fit: mean |err| %.2f%%, max %.2f%%" % (np.mean(np.abs(fit_err)) * 100, np.max(np.abs(fit_err)) * 100))
    L.append("- limiter A (board power, %d dithering capped rows): set point %.1f W (std %.1f W)" % (len(rows_a), p_set, spread))
    L.append("- limiter B (die estimate = P_die + %.2f x tensor power the data factor removes, %d stable capped rows): "
             "%.1f W (std %.1f W); uncapped rows reach at most %.1f W" % (alpha, len(rows_b), b_max, b_spread, free_max))
    L.append("- clock, capped rows: fit MAPE %s%% (max %s%%, n=%s); "
             "uncapped rows: MAPE %s%% (max %s%%, n=%s)" % tuple(
                 ("%.2f" % v if isinstance(v, float) else str(v)) for v in cap_fit + free_all))
    L.append("- memory rail: P_mem = %.1f W + %.3f x P_die + %.1f pJ/B read + %.1f pJ/B write + %.1f W x (1 - exp(-BW / %.2f TB/s))"
             % (mem["m0"], mem["kappa"], mem["e_read"] * 1e12, mem["e_write"] * 1e12, mem["e_act"], mem["R0"] / 1e12))
    L.append("- die: static %.1f W + leakage %.1f W x v^%.0f x (1 + %.3f (T - 50 C)); %.2f pJ per active SM-cycle"
             % (die.coef[0], die.coef[1], die.b, die.lam, die.coef[2] * 1e3))
    L.append("- V-f (normalised voltage of the target clock): " + ", ".join("%.2f GHz %.3f" % (k / 1e9, v) for k, v in zip(vf.knots_hz, vf.v)))
    L.append("- tensor clock ratio f_eff/f_t: " + ", ".join("%.2f GHz %.3f" % (k / 1e9, v) for k, v in rho_knots))
    L += ["", "| event class | energy at V(f_max) |", "|---|---:|"]
    for c in classes:
        L.append("| %s | %.3f pJ |" % (c, e_die[c] * 1e12))
    L += ["", "## operand data factors (x the reference-data energy of the group)", ""]
    for dc in sorted(data_factors):
        L.append("- %s: %s" % (dc, ", ".join("%s %.3f" % kv for kv in sorted(data_factors[dc].items()))))
    L += ["", "## rows", "",
          "| kind | data | SMs | gap | gap2 | ws | loader | note | f meas | f NVML | f pred | P meas | P model | P ctrl | P mem | P mem model | T | cap |",
          "|---|---|---:|---:|---:|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for q in sorted(report, key=lambda q: (q["kind"], q["data"], q["n_sm"], q["gap"], q["ws"], q["loader"], q["gap2"])):
        L.append("| %s | %s | %d | %d | %d | %s | %s | %s | %.0f | %s | %.0f | %.1f | %.1f | %.1f | %s | %s | %.1f | %.2f |" % (
            q["kind"], q["data"], q["n_sm"], q["gap"], q["gap2"], q["ws"], q["loader"],
            (q["excluded"] or ("capped" if q["capped"] else "")), q["f_meas"],
            "%.0f" % q["f_nvml"] if q["f_nvml"] else "-", q["f_pred"], q["p_meas"], q["p_model"], q["p_ctrl"],
            "%.1f" % q["p_mem"] if q["p_mem"] else "-", "%.1f" % q["p_mem_model"] if q["p_mem_model"] else "-", q["t"], q["cap"]))
    return calib, L


if __name__ == "__main__":
    main()
