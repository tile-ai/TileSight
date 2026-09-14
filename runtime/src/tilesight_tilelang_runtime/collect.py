"""Small local NCU process adapter. No shell, privilege or global configuration changes."""

import csv
import io
import os
from pathlib import Path
import subprocess

from .contracts import SCHEMA, artifact, digest, read_json, validate_request, write_json
from .importer import import_csv
from .metrics import METRICS


def _run(argv, *, env=None, timeout=600):
    return subprocess.run(argv, env=env, capture_output=True, text=True, timeout=timeout, check=False)


def query_metrics(ncu, directory, env):
    result = _run([ncu, "--query-metrics", "--query-metrics-mode", "all", "--csv"], env=env)
    path = directory / "metric-query.csv"
    path.write_text(result.stdout, encoding="utf-8")
    (directory / "metric-query.stderr").write_text(result.stderr, encoding="utf-8")
    if result.returncode:
        raise RuntimeError(f"NCU metric query failed (exit {result.returncode})")
    rows = list(csv.reader(io.StringIO(result.stdout)))
    header = next((i for i, row in enumerate(rows) if "Metric name" in row), None)
    if header is None:
        raise ValueError("NCU metric query CSV schema unavailable")
    column = rows[header].index("Metric name")
    return {row[column] for row in rows[header + 1:] if len(row) > column}


def capture(request, output, *, ncu="ncu", timeout=600):
    validate_request(request)
    directory = Path(output)
    directory.mkdir(parents=True, exist_ok=False)
    write_json(directory / "request.json", request)
    config = request["capture"]
    env = {**os.environ, **request.get("environment", {}), "CUDA_VISIBLE_DEVICES": request["device"]["uuid"]}
    provenance = {"collector": "Nsight Compute", "exit_codes": {}}
    observation = {"schema_version": SCHEMA, "status": "failed", "request": request, "request_digest": digest(request),
                   "metrics": {}, "artifacts": [], "provenance": provenance, "diagnostics": []}
    try:
        version = _run([ncu, "--version"], env=env)
        provenance["ncu_version"] = version.stdout.strip()
        provenance["exit_codes"]["version"] = version.returncode
        if version.returncode:
            raise RuntimeError("NCU version query failed")
        available = query_metrics(ncu, directory, env)
        # Launch/device software metrics are emitted by LaunchStats without assuming
        # they appear in the hardware-counter discovery collection.
        requested = request.get("metric_keys", [s.key for s in METRICS])
        selected = [s.name for s in METRICS if s.name in available and s.key in requested]
        provenance["metric_selection"] = {"requested_keys": requested, "selected_names": selected,
                                          "software_section": "LaunchStats", "policy": "section metrics may also be emitted; only raw returned values are supported"}
        if not selected:
            raise RuntimeError("no registered hardware metrics advertised")
        argv = [ncu, "--config-file", "0", "--target-processes", "application-only", "--kernel-name-base", request["target"]["name_base"],
                "--kernel-name", request["target"]["symbol"], "--launch-skip", str(request["target"]["launch_skip"]), "--launch-count", "1",
                "--profile-from-start", config["profile_from_start"], "--replay-mode", config["replay_mode"],
                "--cache-control", config["cache_control"], "--clock-control", config["clock_control"],
                "--section", "LaunchStats", "--metrics", ",".join(selected), "--export", str(directory / "capture"), *request["command"]]
        provenance["command"] = argv
        result = _run(argv, env=env, timeout=timeout)
        for suffix, content in (("stdout", result.stdout), ("stderr", result.stderr)):
            (directory / ("capture." + suffix)).write_text(content, encoding="utf-8")
        provenance["exit_codes"]["capture"] = result.returncode
        if result.returncode:
            raise RuntimeError(f"NCU capture failed (exit {result.returncode}); inspect retained stderr/stdout; no retry or permission workaround")
        receipt_path = request.get("driver_receipt_path")
        if receipt_path:
            provenance["driver_receipt"] = read_json(receipt_path)
            provenance["driver_receipt_artifact"] = artifact(receipt_path)
        report = directory / "capture.ncu-rep"
        if not report.is_file():
            raise RuntimeError("NCU returned success without a report artifact")
        imported = _run([ncu, "--import", str(report), "--page", "raw", "--csv", "--print-units", "base", "--kernel-name-base", request["target"]["name_base"]], env=env)
        provenance["exit_codes"]["import"] = imported.returncode
        csv_path = directory / "capture.csv"
        csv_path.write_text(imported.stdout, encoding="utf-8")
        (directory / "import.stderr").write_text(imported.stderr, encoding="utf-8")
        if imported.returncode:
            raise RuntimeError("NCU report import failed")
        observation = import_csv(csv_path, request, provenance=provenance, available=available)
        observation["artifacts"].extend([artifact(report), artifact(directory / "metric-query.csv")])
    except (OSError, ValueError, RuntimeError, subprocess.TimeoutExpired) as error:
        observation["diagnostics"].append({"code": "collection_failed", "message": str(error)})
    write_json(directory / "observation.json", observation)
    return observation
