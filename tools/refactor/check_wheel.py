"""Offline, isolated wheel acceptance using frozen report data (no GPU or tests imports).

Run after README/source changes are ready: python tools/refactor/check_wheel.py
All build, venv, report and JSON evidence files remain in a fresh artifact directory.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
from email.parser import Parser
import hashlib
import importlib
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
import tomllib
import zipfile

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def digest_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def canonical(value) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def clean_environment() -> dict[str, str]:
    excluded = {
        "PYTHONPATH", "PYTHONHOME", "PYTHONSTARTUP", "VIRTUAL_ENV",
        "TILESIGHT_TILELANG_CALIBRATION_ROOT", "TILESIGHT_SOURCE_ROOT",
        "PIP_INDEX_URL", "PIP_EXTRA_INDEX_URL", "PIP_FIND_LINKS", "PIP_TARGET",
        "PIP_PREFIX", "PIP_USER", "PIP_REQUIRE_VIRTUALENV",
    }
    result = {key: value for key, value in os.environ.items() if key.upper() not in excluded}
    result.update(PIP_NO_INDEX="1", PIP_DISABLE_PIP_VERSION_CHECK="1", PIP_NO_CACHE_DIR="1", PIP_CONFIG_FILE=os.devnull, PYTHONUTF8="1")
    return result


def command(arguments, *, cwd: Path, environment, records, expected=0):
    started = time.perf_counter()
    process = subprocess.run(
        [str(item) for item in arguments], cwd=cwd, env=environment,
        capture_output=True, encoding="utf-8", errors="replace", timeout=300,
    )
    record = {
        "command": [str(item) for item in arguments], "cwd": str(cwd),
        "returncode": process.returncode, "stdout": process.stdout,
        "stderr": process.stderr, "elapsed_s": time.perf_counter() - started,
    }
    records.append(record)
    if process.returncode != expected:
        raise AssertionError(f"unexpected exit {process.returncode}, expected {expected}: {record['command']}; see command stdout/stderr in result.json")
    return process


def _under(path: Path, parent: Path) -> bool:
    return path.resolve().is_relative_to(parent.resolve())


def frozen_payloads(fixtures: Path) -> dict:
    payloads = json.loads((fixtures / "source-reports.json").read_text(encoding="utf-8"))
    historical = json.loads((fixtures / "oracle.json").read_text(encoding="utf-8"))["reports"]
    assert len(payloads) == 5 and set(payloads) == set(historical)
    for name, payload in payloads.items():
        assert digest_bytes(canonical(payload).encode()) == historical[name]["payload"], f"frozen input changed: {name}"
    return payloads


def render_reports(payloads: dict, output: Path) -> dict:
    """Call the production renderers in the invoking process's checked import context."""
    from tilesight_for_tilelang.report import build_report_view_model, render_report_html, render_report_tables

    output.mkdir()
    reports = {}
    for name, payload in payloads.items():
        view = build_report_view_model(payload)
        html = render_report_html(payload, output / (name + ".html"))
        tables = render_report_tables(payload, output / name)
        csv_hashes = {path.stem: digest_bytes(path.read_bytes()) for path in tables.glob("*.csv")}
        assert set(csv_hashes) == {table.name for table in view.tables}, f"rendered table set differs from view: {name}"
        assert json.loads((tables / "report.json").read_text(encoding="utf-8")) == payload
        reports[name] = {
            "payload": digest_bytes(canonical(payload).encode()),
            "view": digest_bytes(canonical(asdict(view)).encode()),
            "html": digest_bytes(html.read_bytes()), "csv": csv_hashes,
        }
    return reports


def compare_reports(actual: dict, reference: dict) -> int:
    assert set(actual) == set(reference), "wheel report set differs from source reference"
    for name, expected in reference.items():
        assert set(actual[name]["csv"]) == set(expected["csv"]), f"wheel CSV table set differs from source reference: {name}"
        assert actual[name] == expected, f"wheel report differs from source reference: {name}"
    count = sum(len(report["csv"]) for report in actual.values())
    assert count == sum(len(report["csv"]) for report in reference.values())
    return count


def source_probe(run_root: Path) -> dict:
    """Generate the reference in a separate -I process from this build's copy."""
    source = (run_root / "s" / "src").resolve()
    assert "PYTHONPATH" not in os.environ and "PYTHONHOME" not in os.environ
    assert Path.cwd().resolve() == (run_root / "probe").resolve()
    assert not any(name == "tilesight_for_tilelang" or name.startswith("tilesight_for_tilelang.") for name in sys.modules)
    sys.path.insert(0, str(source))
    report_module = importlib.import_module("tilesight_for_tilelang.report")
    assert _under(Path(report_module.__file__), source), report_module.__file__
    reports = render_reports(frozen_payloads(run_root / "probe"), run_root / "source-reports")
    origins = {}
    for name, module in tuple(sys.modules.items()):
        assert not name.startswith(("tilesight_for_tilelang.model", "tilelang", "tvm", "torch", "tilesight.")), name
        assert name not in ("tools", "tests") and not name.startswith(("tools.", "tests.")), name
        if name == "tilesight_for_tilelang" or name.startswith("tilesight_for_tilelang."):
            origin = Path(module.__file__).resolve()
            assert _under(origin, source), (name, origin)
            origins[name] = str(origin)
    assert "tilesight_for_tilelang.report" in origins
    return {"source_root": str(source), "module_origins": origins, "reports": reports,
            "html_count": len(reports), "csv_count": sum(len(report["csv"]) for report in reports.values())}


def installed_probe(run_root: Path) -> dict:
    """This code runs from a copied script under the new venv with -I."""
    prefix = (run_root / "venv").resolve()
    assert Path(sys.prefix).resolve() == prefix and sys.prefix != sys.base_prefix
    assert "PYTHONPATH" not in os.environ and "PYTHONHOME" not in os.environ
    assert Path.cwd().resolve() == (run_root / "probe").resolve()
    assert not any(_under(Path(path), run_root / "s") for path in sys.path if path)
    metadata = json.loads((run_root / "build-input.json").read_text(encoding="utf-8"))
    for name in ("tilelang", "tvm", "torch", "tilesight"):
        assert importlib.util.find_spec(name) is None, f"unexpected backend available: {name}"
    distributions = [
        item for item in importlib.metadata.distributions()
        if item.metadata["Name"].lower().replace("_", "-") == metadata["project_name"].lower().replace("_", "-")
    ]
    assert len(distributions) == 1
    distribution = distributions[0]
    assert distribution.version == metadata["project_version"]
    assert _under(Path(distribution.locate_file("")), prefix)

    # Establish the pure import boundary before importing any model compatibility module.
    from tilesight_for_tilelang.contracts.identity.workload import build_stable_workload_identity
    from tilesight_for_tilelang.contracts.runtime import RuntimeRequest
    from tilesight_for_tilelang.runtime import NotImplementedRuntime
    from tilesight_for_tilelang.report import build_report_view_model, render_report_html, render_report_tables
    blocked = [name for name in sys.modules if name == "tilesight_for_tilelang.model" or name.startswith("tilesight_for_tilelang.model.") or name == "tools" or name.startswith("tools.")]
    assert not blocked, blocked
    report_module = importlib.import_module("tilesight_for_tilelang.report")
    assert _under(Path(report_module.__file__), prefix), report_module.__file__
    payloads = frozen_payloads(Path.cwd())
    reference = json.loads((run_root / "source-reference.json").read_text(encoding="utf-8"))
    output = Path("reports")
    reports = render_reports(payloads, output)
    csv_count = compare_reports(reports, reference["reports"])
    report_origins = {}
    for name, module in tuple(sys.modules.items()):
        if name == "tilesight_for_tilelang" or name.startswith("tilesight_for_tilelang."):
            origin = Path(module.__file__).resolve()
            assert _under(origin, prefix), (name, origin)
            report_origins[name] = str(origin)

    identity = build_stable_workload_identity(
        kernel_class="wheel.acceptance.Kernel", test_id="wheel.case",
        resolved_specialization={}, kernel_config={},
        call_arguments={"positional": [], "keyword": {}},
        semantic_entry_identity={
            "provider_status": "single", "concrete_specialization_status": "complete",
            "entry_id": "tke1:" + "a" * 64, "concrete_specialization_id": "tks1:" + "b" * 64,
        }, gpu_architecture="sm_90a", gpu_device_class="H200",
    )
    request = RuntimeRequest(
        request_id="wheel.request", identity=identity, case_id="wheel.case",
        capture_id="wheel.capture", input_artifacts=(), device=dict(identity["gpu_target"]),
        timing_scope="kernel_body", warmup=0, repeats=1,
    )
    runtime = NotImplementedRuntime().run(request)
    runtime.require_request(request)
    assert runtime.status == "not_run" and runtime.statistics is None and runtime.session_id is None
    runtime_view = build_report_view_model(runtime.payload())
    assert runtime_view.overall_status == "not_run"
    runtime_tables = {table.name: table for table in runtime_view.tables}
    assert runtime_tables["runtime_samples"].rows == runtime_tables["runtime_statistics"].rows == ()
    render_report_html(runtime.payload(), output / "runtime-not-run.html")
    assert not any(name.startswith("tilesight_for_tilelang.model.") for name in sys.modules)

    canonical_modules = (
        "contracts.schema.bundle", "contracts.results.validation", "contracts.runtime.results",
        "model.frontend.entry", "model.semantics.resolution", "model.lowering.codec",
        "model.validation.profile", "report.view", "report.html", "runtime.placeholder",
    )
    origins = {}
    for suffix in canonical_modules:
        module = importlib.import_module("tilesight_for_tilelang." + suffix)
        path = Path(module.__file__).resolve()
        assert _under(path, prefix), path
        origins[module.__name__] = str(path)
    aliases = {
        "models": "contracts.core", "public_contracts": "contracts.results.legacy",
        "vnext_codec": "model.codec", "semantic_callees": "model.semantics.catalog.surfaces",
        "source_profile": "model.api", "report_html": "report.html",
    }
    for old, new in aliases.items():
        assert importlib.import_module("tilesight_for_tilelang." + old) is importlib.import_module("tilesight_for_tilelang." + new), old
    from tilesight_for_tilelang import vnext_schema
    from tilesight_for_tilelang.contracts.schema.bundle import AnalysisPlanBundle
    from tilesight_for_tilelang import report_view
    from tilesight_for_tilelang.contracts.report import ReportViewModel
    assert vnext_schema.AnalysisPlanBundle is AnalysisPlanBundle
    assert report_view.ReportViewModel is ReportViewModel
    share = prefix / "share" / "tilesight-for-tilelang" / "calibration_packs"
    assert not list(share.rglob("*.json"))
    import tilesight_for_tilelang as package
    assert not any(hasattr(package, name) for name in ("profile", "profile_primfunc", "profile_tilelang_kernel"))
    for name, module in tuple(sys.modules.items()):
        if name == "tilesight_for_tilelang" or name.startswith("tilesight_for_tilelang."):
            origin = getattr(module, "__file__", None)
            if origin:
                assert _under(Path(origin), prefix), (name, origin)
    assert not any(name == "tests" or name.startswith("tests.") for name in sys.modules)
    return {
        "status": "pass", "installed_distribution": distribution.metadata["Name"],
        "installed_version": distribution.version, "installation_path": str(distribution.locate_file("")),
        "python_prefix": sys.prefix, "canonical_origins": origins, "legacy_aliases": aliases,
        "pure_import_boundary": "pass", "backend_dependencies": "absent", "runtime_status": runtime.status,
        "html_count": len(reports), "csv_count": csv_count, "reports": reports,
        "report_origins": report_origins, "reference_path": str(run_root / "source-reference.json"),
        "calibration_manifest_count": 0, "retired_public_entries_absent": True,
    }


def check_wheel(artifacts_parent: Path | None) -> dict:
    if artifacts_parent is not None:
        artifacts_parent.mkdir(parents=True, exist_ok=True)
    # Short names keep setuptools' nested wheel-data paths below Windows MAX_PATH.
    run_root = Path(tempfile.mkdtemp(prefix="m6-", dir=artifacts_parent)).resolve()
    result = {"status": "running", "artifact_directory": str(run_root), "commands": []}
    environment = clean_environment()
    try:
        source = run_root / "s"
        source.mkdir()
        for name in ("pyproject.toml", "README.md"):
            shutil.copy2(PROJECT_ROOT / name, source / name)
        for name in ("MANIFEST.in", "setup.cfg", "setup.py"):
            if (PROJECT_ROOT / name).is_file():
                shutil.copy2(PROJECT_ROOT / name, source / name)
        for pattern in ("LICENSE*", "COPYING*"):
            for path in PROJECT_ROOT.glob(pattern):
                if path.is_file():
                    shutil.copy2(path, source / path.name)
        shutil.copytree(PROJECT_ROOT / "src", source / "src", ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.egg-info"))
        project = tomllib.loads((source / "pyproject.toml").read_text(encoding="utf-8"))["project"]
        build_input = {
            "project_name": project["name"], "project_version": project["version"],
            "readme_sha256": digest_bytes((source / "README.md").read_bytes()),
            "pyproject_sha256": digest_bytes((source / "pyproject.toml").read_bytes()),
            "calibration_manifest_count": len(list((source / "calibration_packs").glob("*/manifest.json"))),
        }
        (run_root / "build-input.json").write_text(canonical(build_input) + "\n", encoding="utf-8")
        wheels = run_root / "wheels"
        wheels.mkdir()
        print(f"Building offline in {run_root}", file=sys.stderr, flush=True)
        command([sys.executable, "-I", "-m", "pip", "wheel", ".", "--no-deps", "--no-build-isolation", "--no-index", "--wheel-dir", wheels], cwd=source, environment=environment, records=result["commands"])
        wheel_paths = list(wheels.glob("*.whl"))
        assert len(wheel_paths) == 1, wheel_paths
        wheel = wheel_paths[0]
        with zipfile.ZipFile(wheel) as archive:
            retired = ("/calibration_packs/", "/workload_models/", "/physical_extractors/", "/model/lowering/costs.py", "/model/lowering/assembler.py", "/cli.py")
            assert not any(part in name for name in archive.namelist() for part in retired)
            entries = next(name for name in archive.namelist() if name.endswith(".dist-info/entry_points.txt"))
            assert "tilesight-tilelang =" not in archive.read(entries).decode()
            distribution_dirs = {name.split("/")[0] for name in archive.namelist() if name.split("/")[0].endswith(".dist-info")}
            assert len(distribution_dirs) == 1
            metadata_name = next(iter(distribution_dirs)) + "/METADATA"
            wheel_metadata = Parser().parsestr(archive.read(metadata_name).decode("utf-8"))
            # Email METADATA serializes Windows CRLF; compare normalized text.
            assert wheel_metadata.get_payload().replace("\r\n", "\n").strip() == (source / "README.md").read_text(encoding="utf-8").strip(), "wheel README metadata is stale"
        result.update(build_input=build_input, wheel_path=str(wheel), wheel_sha256=digest_bytes(wheel.read_bytes()), wheel_size_bytes=wheel.stat().st_size, wheel_distribution_count=1, wheel_readme_matches=True)
        command([sys.executable, "-I", "-m", "venv", run_root / "venv"], cwd=run_root, environment=environment, records=result["commands"])
        scripts = run_root / "venv" / ("Scripts" if os.name == "nt" else "bin")
        python = scripts / ("python.exe" if os.name == "nt" else "python")
        command([python, "-I", "-m", "pip", "install", "--no-deps", "--no-index", wheel], cwd=run_root, environment=environment, records=result["commands"])
        probe = run_root / "probe"
        probe.mkdir()
        shutil.copy2(Path(__file__), probe / "check_wheel.py")
        for name in ("source-reports.json", "oracle.json"):
            shutil.copy2(PROJECT_ROOT / "tests" / "fixtures" / "refactor" / name, probe / name)
        process = command([sys.executable, "-I", probe / "check_wheel.py", "--source-probe", run_root], cwd=probe, environment=environment, records=result["commands"])
        reference = json.loads(process.stdout)
        (run_root / "source-reference.json").write_text(canonical(reference) + "\n", encoding="utf-8")
        result["source_checks"] = {key: value for key, value in reference.items() if key != "reports"}
        result["source_reference_path"] = str(run_root / "source-reference.json")
        process = command([python, "-I", probe / "check_wheel.py", "--probe", run_root], cwd=probe, environment=environment, records=result["commands"])
        result["installed_checks"] = json.loads(process.stdout)
        for name in ("tilesight-tilelang-source",):
            executable = scripts / (name + (".exe" if os.name == "nt" else ""))
            help_result = command([executable, "--help"], cwd=probe, environment=environment, records=result["commands"])
            assert name in help_result.stdout and "usage:" in help_result.stdout.lower()
        source_cli = scripts / ("tilesight-tilelang-source" + (".exe" if os.name == "nt" else ""))
        # This source fails on import, before any factory or GPU operation.
        missing_dependency = probe / "requires_tilelang.py"
        missing_dependency.write_text("import tilelang\n\ndef kernel():\n    raise AssertionError('must not execute')\n", encoding="utf-8")
        failed = probe / "missing-dependency.json"
        command([source_cli, str(missing_dependency) + ":kernel", "--output", failed], cwd=probe, environment=environment, records=result["commands"], expected=2)
        missing_payload = json.loads(failed.read_text(encoding="utf-8"))
        assert missing_payload["status"] == "failed" and missing_payload["error"]["code"] == "SOURCE_PROFILE_FAILED"
        assert "tilelang" in missing_payload["error"]["message"].lower()
        invalid = probe / "invalid-input.json"
        command([source_cli, str(missing_dependency) + ":kernel", "--input-values", "[]", "--output", invalid], cwd=probe, environment=environment, records=result["commands"], expected=2)
        invalid_payload = json.loads(invalid.read_text(encoding="utf-8"))
        assert invalid_payload["status"] == "failed" and invalid_payload["error"]["code"] == "SOURCE_INPUT_INVALID"
        result["cli_checks"] = {"help": "source pass", "missing_dependency": missing_payload, "invalid_input": invalid_payload, "failure_exit_codes": [2, 2]}
        assert digest_bytes((PROJECT_ROOT / "README.md").read_bytes()) == build_input["readme_sha256"], "README changed during wheel acceptance; build metadata needs a fresh run"
        result["status"] = "pass"
    except Exception as error:
        result.update(status="failed", error=f"{type(error).__name__}: {error}")
    result["evidence_json"] = str(run_root / "result.json")
    (run_root / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return result


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts-parent", type=Path, help="parent for a new unique artifact directory; defaults to the OS temp directory")
    parser.add_argument("--probe", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--source-probe", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.source_probe is not None:
        print(canonical(source_probe(args.source_probe.resolve())))
        return 0
    if args.probe is not None:
        print(canonical(installed_probe(args.probe.resolve())))
        return 0
    result = check_wheel(args.artifacts_parent)
    summary = {key: value for key, value in result.items() if key not in {"commands", "installed_checks"}}
    summary["commands"] = [{key: value for key, value in item.items() if key not in {"stdout", "stderr"}} for item in result["commands"]]
    if "installed_checks" in result:
        summary["installed_checks"] = {key: value for key, value in result["installed_checks"].items() if key != "reports"}
    print(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False))
    return 0 if result["status"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
