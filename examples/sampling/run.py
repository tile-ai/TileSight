"""Replay, refit, or inspect the sampling phase example on a CPU."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import mean

from .phase_model import (
    Scenario, Workload, branch_for, calibrated_extra_us, io_program, per_cta_io, topp_features,
)

HERE = Path(__file__).resolve().parent
PROFILE = HERE / "s5000_profile.json"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def check_dataset(profile, dataset):
    if (
        profile["schema_version"] != 1
        or dataset["schema_version"] != 1
        or profile["architecture"] != dataset["architecture"]
        or profile["kernel_source_commit"] != dataset["kernel_source_commit"]
    ):
        raise ValueError("Dataset and profile schema, architecture, or kernel revision mismatch")


def replay(profile, dataset):
    check_dataset(profile, dataset)
    architecture = dataset["architecture"]
    groups = defaultdict(list)
    rows = []
    for case in dataset["cases"]:
        work = Workload(**case["workload"])
        scenario = Scenario(**case["scenario"])
        k = case.get("k")
        estimate = case["analytical_us"] + calibrated_extra_us(work, scenario, profile, architecture, k)
        actual = case["observed_us"]
        branch = branch_for(work, k)
        metrics = {
            "predicted_us": estimate,
            "observed_us": actual,
            "absolute_error_pct": 100 * abs(estimate / actual - 1),
            "prior_absolute_error_pct": 100 * abs(case["prior_us"] / actual - 1),
        }
        rows.append({
            "operator": work.operator, "shape": [work.batch, work.vocab],
            "dtype": work.dtype, "branch": branch, **metrics,
        })
        groups[work.operator, branch].append(metrics)
    summary = [
        {
            "operator": op, "branch": branch, "cases": len(values),
            "mape_pct": mean(x["absolute_error_pct"] for x in values),
            "prior_mape_pct": mean(x["prior_absolute_error_pct"] for x in values),
            "below_20_pct": sum(x["absolute_error_pct"] < 20 for x in values),
        }
        for (op, branch), values in groups.items()
    ]
    return {"summary": summary, "rows": rows, "excluded": dataset.get("excluded", [])}


def refit_topp(profile, training):
    """Return new FP32 TopP rates from training rows only."""
    import numpy as np
    from scipy.optimize import nnls

    check_dataset(profile, training)
    x, y, weights = [], [], []
    for case in training["cases"]:
        work = Workload(**case["workload"])
        if (work.operator, work.dtype, work.residency) != ("topp", "float32", profile["residency"]):
            raise ValueError("Training case does not match the FP32 TopP profile")
        waves = work.geometry(profile["sm_count"])["waves"]
        x.append(topp_features(work, Scenario(**case["scenario"]), waves))
        measured = case["measured_us"]
        y.append(measured - case["analytical_us"])
        weights.append(1 / max(measured, 50))
    matrix = np.asarray(x)
    if len(matrix) < 5:
        raise ValueError("Need at least five training observations")
    w = np.asarray(weights)
    rates, _ = nnls(matrix * w[:, None], np.asarray(y) * w)
    return {**profile, "rates": {**profile["rates"], "topp_fp32": rates.tolist()}}


def h200_io():
    """Analyze an official fixed fixture's logical I/O with an explicit residency assumption."""
    from tilesight.arch.h200_sxm import H200_SXM
    from tilesight.modeling import program as P

    # 128 row tiles / 4 parts = 32 tiles/CTA; four register and four shared tiles
    # remain on chip. The other 24 tiles/CTA are read again.
    work = Workload(
        "topp", batch=64, vocab=262_144, dtype="float16", threads=256, parts=4,
        residency=2, passes=4, streamed_elements=196_608, grid_barriers=9,
    )
    arch = H200_SXM().set_to_microbench()
    result = P.analyze(io_program(work), arch, options=P.Options(
        cache="none", missing_traffic_policy="assume_miss", kernel_launch_s=0,
    ))
    launch = result.launches["mask"]
    return {
        "scope": "logical I/O estimate; no calibrated search or grid synchronization time",
        "residency_source": "example assumption; supply an occupancy limit for a measured launch",
        "fixture": "v010-toppmaskfwdkernel-large",
        "geometry": work.geometry(arch.sm_count),
        "read_write_bytes_per_cta": per_cta_io(work),
        "analytical_io_us": launch.kernel_body_s * 1e6,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    replay_args = sub.add_parser("replay")
    replay_args.add_argument("--profile", type=Path, default=PROFILE)
    replay_args.add_argument("--cases", type=Path, default=HERE / "s5000_validation.json")
    fit_args = sub.add_parser("fit-topp")
    fit_args.add_argument("--profile", type=Path, default=PROFILE)
    fit_args.add_argument("--training", type=Path, default=HERE / "s5000_topp_training.json")
    fit_args.add_argument("--output", type=Path, required=True)
    sub.add_parser("h200-io")
    args = parser.parse_args()
    if args.command == "h200-io":
        print(json.dumps(h200_io(), indent=2))
    elif args.command == "replay":
        print(json.dumps(replay(read_json(args.profile), read_json(args.cases)), indent=2))
    else:
        result = refit_topp(read_json(args.profile), read_json(args.training))
        with args.output.open("x", encoding="utf-8") as out:
            json.dump(result, out, indent=2)
            out.write("\n")


if __name__ == "__main__":
    main()
