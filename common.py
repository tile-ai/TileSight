"""Helpers shared by the experiment drivers: data files, metrics, process pool, output files."""
import csv
import json
import multiprocessing as mp
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
SINGLE, SUSTAINED = DATA / "single_launch", DATA / "sustained"         # how the GPU was running when a time was taken; see docs/data.md
BASELINES, INPUTS = DATA / "baselines", DATA / "model_inputs"
RESULTS = ROOT / "results"


def read_csv(path):
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


def write_csv(path, rows):
    fields = []
    for r in rows:
        fields += [k for k in r if k not in fields]
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def mape(pairs):
    """pairs = [(predicted, measured)]"""
    return 100 * sum(abs(p - m) / m for p, m in pairs) / len(pairs)


def wmape(pairs):
    """sum |predicted - measured| / sum measured"""
    return 100 * sum(abs(p - m) for p, m in pairs) / sum(m for _, m in pairs)


def time_weighted_mape(rows):
    """rows = [(predicted tok/s, measured tok/s, batch)]; weight = batch / measured (the paper's serving metric)"""
    w = [b / m for _, m, b in rows]
    return 100 * sum(wi * abs(p - m) / m for wi, (p, m, _) in zip(w, rows)) / sum(w)


def pool_map(fn, jobs, nproc, method="fork", fresh=False):
    """One job per task, results in input order. Predictions do not depend on nproc. "spawn" and fresh=True give every job a
    new process, which frees the memory of the previous one."""
    with mp.get_context(method).Pool(min(nproc, max(1, len(jobs))), maxtasksperchild=1 if fresh or method == "spawn" else None) as pool:
        return pool.map(fn, jobs, chunksize=1)


def metric(name, value, n, paper=None, unit="%", note=""):
    """a number of the paper and its recomputed value"""
    return dict(metric=name, value=value, n=n, paper=paper, unit=unit, note=note)


def score(gpu, dataset, model, pairs):
    """errors of one model on one set of measurements"""
    return dict(gpu=gpu, dataset=dataset, model=model, n=len(pairs), mape=mape(pairs), wmape=wmape(pairs))


def finish(out, name, metrics):
    with open(out / (name + ".json"), "w") as fh:
        json.dump(metrics, fh, indent=1)
