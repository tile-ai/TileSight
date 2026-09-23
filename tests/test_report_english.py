"""English presentation must not translate user evidence or change model inputs."""
import copy
import json
import re

import pytest

from tests.test_perfetto_primary_report import source, joint
from tests.test_ncu_runtime_amendment import observation
from tilesight_for_tilelang.report import render_report_bundle
from tilesight_tilelang_runtime.report import build_report, export_report


@pytest.mark.parametrize("mode", ["model", "joint"])
def test_model_and_joint_display_english_without_mutating_input(tmp_path, mode):
    payload = source()
    if mode == "joint":
        payload = joint(payload)
    original = copy.deepcopy(payload)
    directory = render_report_bundle(payload, tmp_path / mode)
    html = (directory / "report.html").read_text(encoding="utf-8")
    assert '<html lang="en">' in html
    assert "Six diagnostic categories" in html
    assert "Evidence and related operations" in html
    assert not re.search(r"[\u4e00-\u9fff]", html)
    for path in directory.glob("*.trace.json"):
        trace = json.loads(path.read_text(encoding="utf-8"))
        assert not re.search(r"[\u4e00-\u9fff]", json.dumps(trace, ensure_ascii=False))
    assert payload == original


def test_runtime_display_english_without_mutating_observation(tmp_path):
    data = observation(tmp_path, {"duration_s": 0.001, "tensor_utilization_pct": 95})
    original = copy.deepcopy(data)
    page = export_report(build_report(data), tmp_path / "runtime")
    html = page.read_text(encoding="utf-8")
    assert '<html lang="en">' in html
    assert "NCU measurement" in html
    assert "Evidence and rules" in html
    assert not re.search(r"[\u4e00-\u9fff]", html)
    trace = json.loads((page.parent / "runtime.trace.json").read_text(encoding="utf-8"))
    assert not re.search(r"[\u4e00-\u9fff]", json.dumps(trace, ensure_ascii=False))
    assert data == original


def test_user_supplied_unicode_evidence_is_preserved(tmp_path):
    payload = source()
    payload["entry"]["kernel_id"] = "用户提供的名称"
    original = copy.deepcopy(payload)
    directory = render_report_bundle(payload, tmp_path / "unicode")
    assert "用户提供的名称" in (directory / "report.html").read_text(encoding="utf-8")
    assert json.loads((directory / "model.json").read_text(encoding="utf-8")) == original
    trace = json.loads(next(directory.glob("*.trace.json")).read_text(encoding="utf-8"))
    assert trace["tilesight"]["entry"]["kernel_id"] == "用户提供的名称"
    assert payload == original
