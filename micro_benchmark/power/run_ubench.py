#!/usr/bin/env python3
"""Run a calibration plan of power_ubench configs on one GPU and append the results to a JSONL file.

    python run_ubench.py --gpu 0 --plan calib --out data/my_gpu/calib.jsonl
    python run_ubench.py --gpu 0 --plan calib --dry-run          # list the runs

Each run is one power_ubench process (one persistent kernel of --ms milliseconds). The plan order is shuffled
with a fixed seed so that chip temperature is not confounded with the config, and a reference config is
re-run every --ref-every runs to track drift (temperature, other users of the box).
"""
import argparse
import json
import os
import random
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))

# warps per block used for each mode when it runs alone (enough to saturate the unit on B6000)
WARPS = {"sleep": 4, "spin": 4, "ffma": 32, "sfu": 32, "mma_f16": 16, "mma_f16h": 16, "mma_bf16": 16,
         "mma_fp8": 16, "lds": 16, "l2rd": 16, "dramrd": 16, "dramwr": 16, "ldsm": 16, "l2cp": 16}


def cfg(mode, sms, pattern="gauss", warps=None, mode2=None, warps2=0, throttle=0, tag="", ms=None, lock=None):
    c = {"mode": mode, "sms": sms, "pattern": pattern, "warps": warps or WARPS[mode], "throttle_ns": throttle,
         "tag": tag}
    if lock:  # "base": the kernel runs under ncu --clock-control base (SM clock locked to base, no root needed)
        c["lock"] = lock
    if mode2:
        c["mode2"] = mode2
        c["warps2"] = warps2
    if ms:
        c["ms"] = ms
    return c


def plan_calib(nsm):
    runs = []
    # A. baselines
    runs.append(cfg("sleep", nsm, tag="A_base"))
    runs.append(cfg("spin", nsm, tag="A_base"))
    runs.append(cfg("spin", nsm, warps=32, tag="A_base"))
    # B. active-SM sweep, gaussian data
    fr = [0.125, 0.25, 0.5, 0.75, 1.0]
    for mode in ["sleep", "spin", "ffma", "sfu", "mma_f16", "mma_f16h", "mma_fp8", "lds", "l2rd", "dramrd", "dramwr"]:
        for f in fr:
            runs.append(cfg(mode, max(1, round(nsm * f)), tag="B_sms"))
    # C. data patterns, all SMs
    for mode in ["ffma", "mma_f16", "mma_f16h", "mma_bf16", "mma_fp8", "lds", "l2rd", "dramrd", "dramwr"]:
        for pat in ["zero", "const", "gauss", "randbits", "sparse:0.5"]:
            if pat == "gauss" and mode in ("ffma", "mma_f16", "mma_f16h", "mma_fp8", "lds", "l2rd", "dramrd", "dramwr"):
                continue  # already in B at f = 1.0
            runs.append(cfg(mode, nsm, pattern=pat, tag="C_pattern"))
    # D. operand toggle rate (resample probability q), tensor
    for q in [0.0, 0.1, 0.25, 0.5, 1.0]:
        runs.append(cfg("mma_f16", nsm, pattern=f"resample:{q}", tag="D_toggle"))
        runs.append(cfg("mma_f16", nsm // 2, pattern=f"resample:{q}", tag="D_toggle"))
    # E. two units at once (additivity check), all SMs and half the SMs
    for n in [nsm, nsm // 2]:
        runs.append(cfg("mma_f16", n, warps=8, mode2="lds", warps2=8, tag="E_mix"))
        runs.append(cfg("mma_f16", n, warps=8, mode2="l2rd", warps2=8, tag="E_mix"))
        runs.append(cfg("mma_f16", n, warps=8, mode2="dramrd", warps2=8, tag="E_mix"))
        runs.append(cfg("ffma", n, warps=16, mode2="dramrd", warps2=8, tag="E_mix"))
        runs.append(cfg("ffma", n, warps=16, mode2="l2rd", warps2=8, tag="E_mix"))
        runs.append(cfg("lds", n, warps=8, mode2="dramwr", warps2=8, tag="E_mix"))
    # F. issue-rate throttling at all SMs
    for t in [500, 2000, 8000]:
        runs.append(cfg("mma_f16", nsm, throttle=t, tag="F_throttle"))
        runs.append(cfg("ffma", nsm, throttle=t, tag="F_throttle"))
        runs.append(cfg("dramrd", nsm, throttle=t, tag="F_throttle"))
    # G. loads that reach the 600 W board cap on B6000 (found in the 01:00 probes): the clock settles where the
    # board power is at the cap, so these are frequency points of the same model at P = P_cap
    for n in [nsm, round(nsm * 0.75), nsm // 2]:
        runs.append(cfg("mma_f16", n, warps=16, mode2="lds", warps2=16, tag="G_cap"))
        runs.append(cfg("mma_f16", n, warps=16, mode2="l2rd", warps2=16, tag="G_cap"))
        runs.append(cfg("mma_f16", n, warps=16, mode2="dramrd", warps2=16, tag="G_cap"))
        runs.append(cfg("mma_f16h", n, warps=16, mode2="lds", warps2=16, tag="G_cap"))
        runs.append(cfg("ffma", n, pattern="randbits", tag="G_cap"))
        runs.append(cfg("mma_fp8", n, pattern="randbits", tag="G_cap"))
    # N. SM clock locked to base (1.85 GHz on B6000) by ncu: a second V-F point for the same activity per cycle
    for mode in ["sleep", "spin", "ffma", "sfu", "mma_f16", "mma_f16h", "mma_bf16", "mma_fp8", "lds", "l2rd",
                 "dramrd", "dramwr"]:
        runs.append(cfg(mode, nsm, tag="N_base", lock="base"))
        runs.append(cfg(mode, nsm // 2, tag="N_base", lock="base"))
    for pat in ["zero", "randbits"]:
        runs.append(cfg("mma_f16", nsm, pattern=pat, tag="N_base", lock="base"))
        runs.append(cfg("ffma", nsm, pattern=pat, tag="N_base", lock="base"))
    runs.append(cfg("mma_f16", nsm, warps=16, mode2="lds", warps2=16, tag="N_base", lock="base"))
    runs.append(cfg("mma_f16", nsm, warps=16, mode2="dramrd", warps2=16, tag="N_base", lock="base"))
    runs.append(cfg("mma_fp8", nsm, pattern="randbits", tag="N_base", lock="base"))
    return runs


def plan_smoke(nsm):
    return [cfg("idle", nsm, warps=1, tag="smoke", ms=1500), cfg("ffma", nsm, tag="smoke", ms=1500),
            cfg("mma_f16", nsm, tag="smoke", ms=1500), cfg("lds", nsm, tag="smoke", ms=1500),
            cfg("l2rd", nsm, tag="smoke", ms=1500), cfg("dramrd", nsm, tag="smoke", ms=1500),
            cfg("dramwr", nsm, tag="smoke", ms=1500), cfg("sfu", nsm, tag="smoke", ms=1500)]


def plan_soak(nsm):
    # long heavy runs: power against temperature at a fixed clock (uncapped), and clock against temperature at the
    # cap (leakage grows with T, so the capped clock should drift down as the chip warms)
    return [cfg("mma_f16", nsm, tag="H_soak", ms=60000), cfg("mma_f16", nsm, warps=16, mode2="lds", warps2=16,
                                                              tag="H_soak", ms=60000)]


def plan_supp_cp(nsm):
    """Supplement: the GEMM operand paths,
    L2 -> SMEM fills with cp.async (l2cp) and SMEM -> registers with ldmatrix (ldsm), in the same groups as calib."""
    runs = []
    for mode in ["l2cp", "ldsm"]:
        for f in [0.25, 0.5, 0.75, 1.0]:
            runs.append(cfg(mode, max(1, round(nsm * f)), tag="B_sms"))
        for pat in ["zero", "randbits"]:
            runs.append(cfg(mode, nsm, pattern=pat, tag="C_pattern"))
        runs.append(cfg(mode, nsm, tag="N_base", lock="base"))
        runs.append(cfg(mode, nsm // 2, tag="N_base", lock="base"))
    for n in [nsm, round(nsm * 0.75)]:
        runs.append(cfg("mma_f16h", n, warps=16, mode2="l2cp", warps2=16, tag="G_cap"))
        runs.append(cfg("mma_f16h", n, warps=16, mode2="ldsm", warps2=16, tag="G_cap"))
        runs.append(cfg("mma_f16", n, warps=16, mode2="l2cp", warps2=16, tag="G_cap"))
    runs.append(cfg("mma_f16h", nsm, warps=16, mode2="l2cp", warps2=16, tag="N_base", lock="base"))
    runs.append(cfg("mma_f16h", nsm, warps=16, mode2="ldsm", warps2=16, tag="N_base", lock="base"))
    for n in [nsm, nsm // 2]:  # held out: additivity with the new roles
        runs.append(cfg("ffma", n, warps=16, mode2="l2cp", warps2=8, tag="E_mix"))
        runs.append(cfg("ldsm", n, warps=8, mode2="l2cp", warps2=8, tag="E_mix"))
    return runs


PLANS = {"calib": plan_calib, "smoke": plan_smoke, "soak": plan_soak, "supp_cp": plan_supp_cp}
WARPS["idle"] = 1


NCU_BASE = ["ncu", "--clock-control", "base", "--cache-control", "none", "--kernel-name", "stress_kernel",
            "--metrics", "sm__cycles_elapsed.avg.per_second"]


def to_argv(binary, c, out, ms, skip_ms, series):
    a = (NCU_BASE if c.get("lock") == "base" else []) + [binary, "--mode", c["mode"], "--sms", str(c["sms"]), "--warps", str(c["warps"]), "--pattern",
         c["pattern"], "--ms", str(c.get("ms", ms)), "--skip-ms", str(min(skip_ms, c.get("ms", ms) / 2)),
         "--throttle-ns", str(c["throttle_ns"]), "--tag", c["tag"], "--out", out]
    if c.get("mode2"):
        a += ["--mode2", c["mode2"], "--warps2", str(c["warps2"])]
    if not series:
        a.append("--no-series")
    return a


def has_fp8(gpu):
    """the FP8 tensor instruction came after the A100 (compute capability 8.0)"""
    p = subprocess.run(["nvidia-smi", "-i", str(gpu), "--query-gpu=compute_cap", "--format=csv,noheader"], capture_output=True, text=True)
    try:
        return float(p.stdout) >= 8.9
    except ValueError:
        return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", required=True, help="physical GPU index (CUDA_VISIBLE_DEVICES)")
    ap.add_argument("--plan", default="calib", choices=sorted(PLANS))
    ap.add_argument("--out", default=None)
    ap.add_argument("--binary", default=os.path.join(HERE, "build", "power_ubench"))
    ap.add_argument("--nsm", type=int, default=188)
    ap.add_argument("--ms", type=float, default=5000)
    ap.add_argument("--skip-ms", type=float, default=2000)
    ap.add_argument("--gap-s", type=float, default=1.0)
    ap.add_argument("--ref-every", type=int, default=12)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-shuffle", action="store_true")
    ap.add_argument("--no-series", action="store_true")
    ap.add_argument("--only", default=None, help="comma-separated tag prefixes to keep, e.g. B_sms,C_pattern")
    ap.add_argument("--modes", default=None, help="comma-separated modes: keep runs that use one of them")
    ap.add_argument("--no-ref", action="store_true", help="no R_ref runs")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    runs = PLANS[args.plan](args.nsm)
    if not has_fp8(args.gpu):
        runs = [r for r in runs if r["mode"] != "mma_fp8"]
        print("no FP8 tensor instruction on this GPU, FP8 runs skipped", file=sys.stderr)
    if args.only:
        keep = tuple(args.only.split(","))
        runs = [r for r in runs if r["tag"].startswith(keep)]
    if args.modes:
        ms = set(args.modes.split(","))
        runs = [r for r in runs if r["mode"] in ms or r.get("mode2") in ms]
    if not args.no_shuffle:
        random.Random(args.seed).shuffle(runs)
    if args.ref_every > 0 and args.plan == "calib" and not args.no_ref:
        ref = cfg("mma_f16", args.nsm, tag="R_ref")
        with_ref = []
        for i, r in enumerate(runs):
            if i % args.ref_every == 0:
                with_ref.append(dict(ref))
            with_ref.append(r)
        with_ref.append(dict(ref))
        runs = with_ref
    est = sum(r.get("ms", args.ms) / 1000 + 1.5 + args.gap_s + (6 if r.get("lock") else 0) for r in runs)
    print(f"{len(runs)} runs, about {est / 60:.1f} min", file=sys.stderr)
    if args.dry_run:
        for r in runs:
            print(json.dumps(r))
        return
    out = args.out or os.path.join(HERE, "results", f"{args.plan}_gpu{args.gpu}.jsonl")
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(args.gpu), CUDA_DEVICE_ORDER="PCI_BUS_ID")
    t0, failed = time.time(), 0
    for i, r in enumerate(runs):
        argv = to_argv(args.binary, r, out, args.ms, args.skip_ms, not args.no_series)
        p = subprocess.run(argv, env=env, capture_output=True, text=True)
        line = [x for x in (p.stderr or "").strip().splitlines() if x.startswith("[")]
        msg = line[-1] if line else ""
        print(f"[{i + 1}/{len(runs)} {time.time() - t0:6.0f}s] rc={p.returncode} {msg}", file=sys.stderr, flush=True)
        if p.returncode != 0:
            failed += 1
            print(p.stdout, p.stderr, file=sys.stderr)
        time.sleep(args.gap_s)
    if failed:
        sys.exit("%d of %d runs failed" % (failed, len(runs)))


if __name__ == "__main__":
    main()
