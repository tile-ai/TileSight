"""Runtime ineligibility does not overwrite a completed middle model."""
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from tilesight_for_tilelang.model.frontend.capture import CaptureError


def test_joint_retains_baseline_without_applying_observation(monkeypatch, tmp_path):
    from tilesight_tilelang_runtime import joint
    from tilesight_tilelang_runtime.contracts import digest
    from tilesight_tilelang_runtime.report import build_report, export_report
    from tests.test_ncu_runtime_amendment import observation
    from tests.test_manifest_contracts import manifest_v4
    baseline = {"status": "complete", "compiled_execution": {"device_execution": None}}
    monkeypatch.setattr(joint, "load_profile", lambda entry: SimpleNamespace(
        native=SimpleNamespace(status="complete"), payload=lambda: baseline))
    def reject(*args, **kwargs):
        raise CaptureError("RUNTIME_ASSOCIATION_UNPROVED", "not adopted")
    monkeypatch.setattr(joint, "make_manifest", reject)
    monkeypatch.setattr(joint, "select_inputs", lambda *a, **k: pytest.fail("observation selected"))
    observed = observation(tmp_path, {"duration_s": 1e-6})
    observed["request"]["source_manifest"] = manifest_v4()
    observed["request"]["source_manifest"]["source_index"]["operations"] = []
    observed["request_digest"] = digest(observed["request"])
    result = joint.run_joint(observed, {})
    assert result["status"] == result["joint_status"] == "not_eligible"
    assert result["model_status"] == "complete" and result["baseline"] == baseline
    assert not result["applied_execution"] and not result["applied_memory"]
    report = build_report(observed, result)
    assert report["comparison"] is None
    assert report["joint_result"]["baseline"] == baseline
    export_report(report, tmp_path / "report")
    assert not (tmp_path / "report/joint-model").exists()
    assert "RUNTIME_ASSOCIATION_UNPROVED" in (tmp_path / "report/report.html").read_text(encoding="utf-8")
    with pytest.raises(ValueError, match="different observation"):
        build_report(observed, {**result, "observation_digest": "wrong"})


def test_collector_stops_before_ncu_for_unassociated_middle(tmp_path, monkeypatch):
    root = Path(__file__).resolve().parents[1]
    monkeypatch.syspath_prepend(str(root / "tools/capture"))
    spec = importlib.util.spec_from_file_location("optional_ncu_validator", root / "tools/capture/validate_ncu_joint.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    from tilesight_for_tilelang.model import api
    from tilesight_tilelang_runtime import joint, collect
    monkeypatch.setattr(api, "prepare_source_file", lambda **kw: object())
    def reject(*args, **kwargs):
        raise CaptureError("RUNTIME_ASSOCIATION_UNPROVED", "not adopted")
    monkeypatch.setattr(joint, "prepare_manifest", reject)
    from tilesight_tilelang_runtime import preparation
    monkeypatch.setattr(preparation, "prepare_runtime", reject)
    monkeypatch.setattr(collect, "capture", lambda *a, **kw: pytest.fail("NCU called"))
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"cases": [{"id": "optional", "entry": {}}]}))
    output = tmp_path / "result"
    monkeypatch.setattr("sys.argv", ["validator", "--config", str(config), "--output", str(output),
                                   "--ncu", "not-run", "--driver", "not-run"])
    module.main()
    record = json.loads((output / "results.json").read_text())[0]
    assert record["status"] == record["joint_status"] == "not_eligible"
    assert record["capture_status"] == "not_started" and record["model_status"] == "not_run"
