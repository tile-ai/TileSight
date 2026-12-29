"""Recompute the results of the paper and of the refined model on a CPU, from the bundled models and GPU measurements.

    python run.py            # everything, about 20 min
    python run.py smoke      # under a minute: checks the installation with a subset
    python run.py paper      # only the paper's model and numbers (Figs. 4-10)
    python run.py refined    # only the refined model: short and sustained runs, schedule pruning

The last line is the verdict: "Overall: PASS" if every error matches the reference and the paper.
Writes to results/<version>/: SUMMARY.md, one CSV row per configuration, JSON metrics, logs and figures.
"""
import argparse
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import common as C

EXPERIMENTS = {"paper": ["gemm", "fa", "cache", "dist", "vllm"],
               "refined": ["fa4", "ulysses", "fused", "fa3", "gemm_h200", "gemm_b200", "gemm_b6000", "gemm_a100", "gemm_mi210", "collectives", "pruning"]}
SMOKE = {"paper": ["gemm", "fa", "dist", "vllm"], "refined": ["gemm_b6000", "collectives"]}
NEEDS = {"gemm": "gemm", "fa3": "fa_new", "fa4": "fa_new", "ulysses": "dist", "fused": "dist", "collectives": "dist"}      # refined -> predictions of the paper's model
ENV = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONHASHSEED="0", CUDA_VISIBLE_DEVICES="", MPLBACKEND="Agg", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
TOLERANCE = 0.05            # against expected/; absolute, in the metric's unit
PAPER_TOLERANCE = 0.1       # against the numbers printed in the paper


def run_one(version, name, jobs):
    out = C.RESULTS / version
    out.mkdir(parents=True, exist_ok=True)
    (out / (name + ".json")).unlink(missing_ok=True)
    t = time.time()
    with open(out / (name + ".log"), "w") as log:
        rc = subprocess.run([sys.executable, str(C.ROOT / version / "exp.py"), name, str(out), str(jobs)], stdout=log, stderr=subprocess.STDOUT, env=ENV).returncode
    print("%-8s %-12s %-6s %6.1f s" % (version, name, "ok" if rc == 0 else "FAILED", time.time() - t), flush=True)
    return rc == 0


def run_many(version, names, jobs, parallel):
    if "fa4" in names and len(names) > 1:                   # by far the longest: first and on its own
        return run_one(version, "fa4", jobs) and run_many(version, [n for n in names if n != "fa4"], jobs, parallel)
    if "pruning" in names and len(names) > 1:               # uses the most memory: last and on its own
        return run_many(version, [n for n in names if n != "pruning"], jobs, parallel) and run_one(version, "pruning", jobs)
    parallel = max(1, min(parallel, len(names), jobs // 4))
    with ThreadPoolExecutor(parallel) as ex:
        return all(ex.map(lambda n: run_one(version, n, max(1, jobs // parallel)), names))


def load(version, names):
    return [m for n in names if (C.RESULTS / version / (n + ".json")).exists() for m in json.load(open(C.RESULTS / version / (n + ".json")))]


def expected(version, key):
    return {key(m): m for m in json.load(open(C.ROOT / "expected" / (version + ".json")))}

CHECKS = []                 # one bool per comparison


def verdict(a, b, tolerance=TOLERANCE):
    CHECKS.append(abs(a - b) <= tolerance)
    if not CHECKS[-1]:
        return "**no** (%+.2f)" % (a - b)
    return "yes" if abs(a - b) <= TOLERANCE else "yes (%+.2f)" % (a - b)


def same(m, ref):
    """both errors of a result against the reference: the first difference, if any"""
    a, b = verdict(m["mape"], ref["mape"]), verdict(m["wmape"], ref["wmape"])
    return b if a == "yes" else a


def missing():
    CHECKS.append(False)
    return "no reference"


def summary_paper(names):
    ref = expected("paper", lambda m: m["metric"])
    lines = ["| Result | n | Paper | Recomputed | Within %.1f of the paper | Same as expected/ |" % PAPER_TOLERANCE, "|---|---:|---:|---:|---|---|"]
    for m in load("paper", names):
        lines.append("| %s | %d | %s | %.2f %s | %s | %s |" % (m["metric"] + (" (%s)" % m["note"] if m["note"] else ""), m["n"], "" if m["paper"] is None else "%.2f" % m["paper"],
                                                             m["value"], m["unit"], "" if m["paper"] is None else verdict(m["value"], m["paper"], PAPER_TOLERANCE), verdict(m["value"], ref[m["metric"]]["value"])))
    return "Model of the paper", lines


def summary_refined(names):
    def key(m):
        return m["gpu"], m["dataset"], m["model"]
    ms = load("refined", names)
    prune = [m for m in ms if "loss" in m]
    ms = [m for m in ms if "loss" not in m]
    every = json.load(open(C.ROOT / "expected" / "refined.json"))
    ref, ref_loss = {key(m): m for m in every if "loss" not in m}, {m["space"]: m for m in every if "loss" in m}
    by = {key(m): m for m in ms}
    lines = ["MAPE / wMAPE in %. All models in a row are compared with the same measurements. One refined model predicts both kinds of runs."]
    order = ["GEMM,", "FA3", "FA4", "AG+GEMM", "GEMM+RS", "Ulysses", "all fused", "all coll", "all dist"]
    for title, text, single in (("Short runs", "From an idle GPU: 15 launches of a kernel, or 25 iterations of a distributed kernel. The first 5 are not timed. For about 50 to 100 ms the GPU may exceed its rated power.", True),
                                ("Sustained runs", "Launches back to back for 1 s or more, or 4 s of iterations. The board stays at its rated power.", False)):
        sets = [k for k in dict.fromkeys(k[:2] for k in by) if ("single launch" in k[1] or "short run" in k[1]) == single and ((*k, "refined, no DVFS") in by or (*k, "refined") in by) and "PipeWeave" not in k[1]]
        sets.sort(key=lambda k: next((n for n, o in enumerate(order) if k[1].startswith(o)), len(order)))
        if not sets:
            continue
        lines += ["", "### " + title, "", text, "", "| Measurement | GPU | n | Paper's model | Refined, no DVFS | Refined, DVFS |", "|---|---|---:|---:|---:|---:|"]
        for k in sets:
            cell = ["%.2f / %.2f" % (x["mape"], x["wmape"]) if x else "" for x in (by.get((*k, c)) for c in ("paper", "refined, no DVFS", "refined, DVFS"))]
            if (*k, "refined") in by:                                              # collectives have no clock-dependent part
                cell[1:] = ["%.2f / %.2f" % (by[*k, "refined"]["mape"], by[*k, "refined"]["wmape"]), "same"]
            lines.append("| %s | %s | %d | %s |" % (k[1].replace(", sustained", "").replace(", single launch", "").replace(", short run", "").replace(", 4 s run", ""), k[0], by[*k, "paper"]["n"], " | ".join(cell)))
    if prune:
        lines += ["", "### Schedule pruning on several GPUs", "", "Loss: slowdown of the best kept configuration against the best measured one, mean over the spaces, in %.", "",
                  "| Search spaces | n | Configurations | Kept | Loss | Worst | Random choice | Same as expected/ |", "|---|---:|---:|---:|---:|---:|---:|---|"]
        lines += ["| %s | %d | %d | %d | %.2f | %.2f | %.2f | %s |" % (m["space"], m["n"], m["configs"], m["kept"], m["loss"], m["worst"], m["random_loss"],
                                                                      verdict(m["loss"], ref_loss[m["space"]]["loss"]) if m["space"] in ref_loss else missing()) for m in prune]
    if not ms:
        return "Refined model", lines[2:]
    lines += ["", "### All results, with baselines", "", "| GPU | Measurement | Model | n | MAPE % | wMAPE % | Same as expected/ |", "|---|---|---|---:|---:|---:|---|"]
    lines += ["| %s | %s | %s | %d | %.2f | %.2f | %s |" % (m["gpu"], m["dataset"], m["model"], m["n"], m["mape"], m["wmape"], same(m, ref[key(m)]) if key(m) in ref else missing()) for m in ms]
    return "Refined model", lines


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", nargs="?", default="all", choices=["smoke", "paper", "refined", "all"], help="default: all")
    ap.add_argument("--jobs", type=int, default=min(32, len(os.sched_getaffinity(0))), help="worker processes in total (default: CPUs, at most 32)")
    ap.add_argument("--only", nargs="+", metavar="EXPERIMENT", help="; ".join("%s: %s" % (v, " ".join(e)) for v, e in EXPERIMENTS.items()))
    a = ap.parse_args()
    todo = {v: e for v, e in (SMOKE if a.what == "smoke" else EXPERIMENTS).items() if a.what in ("smoke", "all", v)}
    if a.only:
        todo = {v: [e for e in es if e in a.only] for v, es in todo.items()}
    if not any(todo.values()):
        ap.error("no such experiment")
    start, ok = time.time(), True
    first = list(todo.get("paper", []))
    needed = [NEEDS[e.split("_")[0]] for e in todo.get("refined", []) if e != "pruning"]
    first += [n for n in dict.fromkeys(needed) if n not in first]               # the refined tables also show the paper's model
    extra = []
    if first:
        ok &= run_many("paper", first, a.jobs, 3)
    if ok and todo.get("refined"):
        ok &= run_many("refined", todo["refined"], a.jobs, 3)
        if ok and {"collectives", "fused", "ulysses"} <= set(todo["refined"]):
            ok &= run_one("refined", "combine", 1)
            extra.append("combine")
        if ok and {"gemm_h200", "gemm_b200", "gemm_b6000", "gemm_a100"} <= set(todo["refined"]):
            ok &= run_one("refined", "combine_gemm", 1)
            extra.append("combine_gemm")
    if not ok:
        sys.exit("some experiments failed; see results/*/*.log")
    for v, names in todo.items():
        if names:
            title, lines = (summary_paper if v == "paper" else summary_refined)(names + (extra if v == "refined" else []))
            text = "\n".join(lines) + "\n"
            (C.RESULTS / v / "SUMMARY.md").write_text("# %s\n\n%s" % (title, text))
            print("\n%s\n\n%s" % (title.upper(), text))
    if a.what != "smoke":
        import plots
        for p in plots.draw([v for v, names in todo.items() if names]):
            print("figure:", p.relative_to(C.ROOT))
    print("total %.0f s" % (time.time() - start))
    print("Overall: %s (%d of %d checks passed)" % ("PASS" if CHECKS and all(CHECKS) else "FAIL", sum(CHECKS), len(CHECKS)))
    if not (CHECKS and all(CHECKS)):
        sys.exit(1)


if __name__ == "__main__":
    main()
