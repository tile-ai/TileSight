"""Join exact-source CUPTI records with frozen refactor and experiment results."""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import median


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--measurements", type=Path, nargs="+", required=True)
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--refactor-results", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    models = {r["case"]: r for r in json.loads(args.models.read_text())}
    records, directories = [], {}
    for directory in args.measurements:
        for record in json.loads((directory / "statistics.json").read_text()):
            key = (record["case"], record["policy"], record["session"])
            if key in directories:
                raise ValueError(f"duplicate completed session: {key}")
            directories[key] = directory
            records.append(record)
    results = []
    for case in ("gemm", "attention"):
        refactor_file = args.refactor_results / f"{case}.json"
        refactor = json.loads(refactor_file.read_text())
        for policy in ("same_address", "rotating"):
            sessions = sorted((r for r in records if r["case"] == case and r["policy"] == policy),
                              key=lambda r: r["session"])
            if [r["session"] for r in sessions] != [1, 2, 3]:
                raise ValueError("three independent sessions required")
            clocks, checks = set(), []
            for record in sessions:
                prefix = directories[(case, policy, record["session"])] / f"{case}-{policy}-{record['session']}"
                metadata = json.loads(prefix.with_suffix(".json").read_text())
                if (metadata["source_sha256"] != refactor["entry"]["source_file_hash"]
                    or metadata["tir_sha256"] != models[case]["tir_sha256"]
                    or metadata["factory"] != refactor["entry"]["factory_args"]
                    or metadata["specialization"] != refactor["entry"]["specialization"]):
                    raise ValueError("source/parameter/TIR identity mismatch")
                if record["instances"] != 30 or not metadata["correctness"]["passed"]:
                    raise ValueError("sample count/correctness failed")
                checks.append(metadata["correctness"])
                for sample in json.loads(Path(str(prefix)+".monitor.json").read_text()):
                    if "error" in sample:
                        raise ValueError("device monitor failed")
                    parts = [s.strip() for s in sample["device"].split(",")]
                    clocks.add(tuple(parts[2:4]))
            measured = median(r["median_s"] for r in sessions)
            spread = (max(r["median_s"] for r in sessions)-min(r["median_s"] for r in sessions))/measured
            interval_spread = [(r["p90_s"]-r["p10_s"])/r["median_s"] for r in sessions]
            old = refactor["results"]["kernel_body_latency"]["seconds"]
            new = models[case]["profile"]["results"]["kernel_body_latency"]["seconds"]
            results.append({
                "case": case, "policy": policy,
                "cupti_us": measured*1e6,
                "session_medians_us": [r["median_s"]*1e6 for r in sessions],
                "refactor_us": old*1e6, "experiment_us": new*1e6,
                "refactor_error_percent": (old/measured-1)*100,
                "experiment_error_percent": (new/measured-1)*100,
                "session_spread": spread, "p90_minus_p10_over_median": interval_spread,
                "clocks": sorted(clocks), "stable": spread < 0.05 and max(interval_spread) < 0.05
                    and clocks == {("1500 MHz", "3201 MHz")},
                "correctness": checks, "statistics": sessions,
                "source_sha256": metadata["source_sha256"], "tir_sha256": metadata["tir_sha256"],
                "refactor_result_sha256": hashlib.sha256(refactor_file.read_bytes()).hexdigest(),
            })
    payload = {"scope": "exact examples, no model changes or fitting",
               "aggregation": "median of three independent CUPTI session medians; 30 kernels each",
               "errors": "(model / CUPTI - 1) * 100", "results": results}
    args.output.write_text(json.dumps(payload, indent=2)+"\n")
    for r in results:
        print({k: r[k] for k in ("case", "policy", "cupti_us", "refactor_error_percent", "experiment_error_percent", "stable")})


if __name__ == "__main__":
    main()
