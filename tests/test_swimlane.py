"""Swimlane view of a periodic loop schedule (``program/swimlane.py``): data, page and CLI."""

import json
import re
from dataclasses import replace

import pytest

from tilesight.arch.h200_sxm import H200_SXM
from tilesight.core.periodic_schedule import SHARED_RESOURCES
from tilesight import program as sight
from tilesight import examples as ex
from tilesight.program import swimlane

ARCH = H200_SXM().set_to_microbench()
CONTEXT = sight.Context(latency_model=sight.H200_SXM_LATENCY)


@pytest.fixture(scope="module")
def gemm():
    program = ex.gemm_program(m=512, n=512, k=512, dtype="bf16")
    return program, swimlane.swimlane_data(program, ARCH, context=CONTEXT)


@pytest.fixture(scope="module")
def fa3_ws():
    program = ex.fa3_ws_program(batch=1, heads=2, seq_len=768, head_dim=64)
    return program, swimlane.swimlane_data(program, ARCH, context=CONTEXT, both_endpoints=True, label="fa3_ws d64")


def _actors(program):
    return {site.op.op_id: site.op.actor for site in program.op_sites()}


def _check_schedule(program, schedule):
    actors = _actors(program)
    for phase in schedule["phases"]:
        assert phase["actor"] == actors[phase["name"]]                  # every phase is an op of the program
    assert schedule["actors"] == list(dict.fromkeys(a for a in schedule["actors"]))
    assert set(schedule["actors"]) == {phase["actor"] for phase in schedule["phases"]}
    assert min(phase["start_s"] for phase in schedule["phases"]) == 0.0
    used = {use["resource"] for phase in schedule["phases"] for use in phase["uses"]}
    assert set(schedule["resources"]) == used and not used & SHARED_RESOURCES
    assert set(schedule["shared_service_s"]) <= SHARED_RESOURCES
    ii, bounds = schedule["ii_s"], schedule["bounds_s"]
    assert max(bounds["resource"], bounds["recurrence"], bounds["credit"]) <= ii * (1 + 1e-9)
    assert schedule["best_ii_s"] <= ii <= schedule["worst_ii_s"]
    for resource in used:                                               # exclusive: no overlap modulo the II
        spans = sorted(((phase["start_s"] + use["offset_s"]) % ii, use["service_s"])
                       for phase in schedule["phases"] for use in phase["uses"] if use["resource"] == resource)
        ends = [begin + service for begin, service in spans]
        assert all(ends[i] <= spans[i + 1][0] + 1e-6 * ii for i in range(len(spans) - 1))
        assert ends[-1] <= spans[0][0] + ii + 1e-6 * ii
    assert json.loads(json.dumps(schedule)) == schedule                 # plain JSON types only


def test_gemm_data(gemm):
    program, data = gemm
    assert data["format"] == swimlane.FORMAT and len(data["schedules"]) == 1
    schedule = data["schedules"][0]
    _check_schedule(program, schedule)
    assert (schedule["loop"], schedule["work_group"], schedule["endpoint"], schedule["ii_mode"]) == (
        "main/k", "default", "best", "periodic_best")
    assert schedule["trip_count"] == 8 and schedule["program_total_s"] > 0.0
    assert [phase["name"] for phase in schedule["phases"]] == ["load_A", "load_B", "mma"]
    assert schedule["actors"] == ["producer", "tensor"]
    result = sight.analyze(program, ARCH, options=sight.Options(cache="fast", ii_mode="periodic_best"), context=CONTEXT)
    assert schedule["ii_s"] == pytest.approx(result.regions["main/k"].groups[0].ii.selected_ii_s, rel=1e-12)
    assert schedule["program_total_s"] == pytest.approx(result.program.total_s, rel=1e-12)


def test_fa3_ws_both_endpoints(fa3_ws):
    program, data = fa3_ws
    best, worst = data["schedules"]
    for schedule in (best, worst):
        _check_schedule(program, schedule)
    assert (best["endpoint"], best["ii_mode"], worst["endpoint"], worst["ii_mode"]) == (
        "best", "periodic_best", "worst", "periodic_worst")
    assert best["ii_s"] < worst["ii_s"]
    assert best["worst_ii_s"] == pytest.approx(worst["ii_s"]) and worst["best_ii_s"] == pytest.approx(best["ii_s"])
    assert best["program_total_s"] < worst["program_total_s"]
    assert best["periodic_dag_digest"] == worst["periodic_dag_digest"] and not best["notes"] and not worst["notes"]
    assert (best["label"], worst["label"]) == ("fa3_ws d64 · best", "fa3_ws d64 · worst")
    assert best["actors"] == ["producer", "tensor", "wg0", "wg1", "wg2", "lifetime_K_s", "lifetime_V_s"]
    derived = {phase["actor"] for phase in best["phases"] if phase["derived"]}
    assert derived == {"lifetime_K_s", "lifetime_V_s"}


def test_window_starts_make_the_critical_cycle_tight(gemm, fa3_ws):
    """``start_s`` is per window: every critical-cycle edge holds with equality once its logical iteration
    distance is turned into a window distance (distance - offset(to) + offset(from))."""

    for schedule in gemm[1]["schedules"] + fa3_ws[1]["schedules"]:
        cycle = schedule["critical_cycle"]
        assert cycle["found"] and cycle["cycle_ii_s"] == pytest.approx(schedule["ii_s"], rel=1e-5)
        phases = {phase["name"]: phase for phase in schedule["phases"]}
        for edge in cycle["edges"]:
            source, target = phases[edge["from"]], phases[edge["to"]]
            windows = edge["iteration_distance"] - target["iteration_offset"] + source["iteration_offset"]
            slack = target["start_s"] + windows * schedule["ii_s"] - source["start_s"] - edge["weight_s"]
            assert abs(slack) <= 1e-5 * schedule["ii_s"]
            assert (edge["resource"] is not None) == (edge["kind"] == "resource_order")


def test_loop_local_ii_mode_keeps_the_other_endpoint_without_totals():
    launch = ex.fa3_program(batch=1, heads=4, seq_len=768, head_dim=64, block_m=192, block_n=192,
                            pv_via_smem=True).launches[0]
    local = sight.Program((replace(launch, body=replace(launch.body, ii_mode="periodic_worst")),), name="local")
    best, worst = swimlane.swimlane_data(local, ARCH, both_endpoints=True)["schedules"]
    assert worst["ii_mode"] == "periodic_worst" and worst["program_total_s"] is not None
    assert best["ii_mode"] is None and best["program_total_s"] is None and best["ii_s"] < worst["ii_s"]
    assert any("Loop.ii_mode=periodic_worst" in note for note in best["notes"])


def _sections(page):
    return re.findall(r'<section class="case".*?</section>', page, re.S)


def test_page_is_self_contained_and_shows_every_lane(fa3_ws):
    _program, data = fa3_ws
    page = swimlane.render_html(data)
    assert page.startswith("<!doctype html>") and page.rstrip().endswith("</html>")
    for remote in ("http://", "https://", "<link", " src=", "@import", "url(//"):
        assert remote not in page
    assert "prefers-color-scheme: dark" in page and page.count("<button type=\"button\" aria-pressed") == 2   # picker
    sections = _sections(page)
    assert len(sections) == 2
    for section, schedule in zip(sections, data["schedules"]):
        lanes = re.findall(r'<text class="ln[^"]*" [^>]*>([^<]+)</text>', section)
        assert lanes == schedule["actors"] + schedule["resources"]
        assert not set(lanes) & SHARED_RESOURCES
        for phase in schedule["phases"]:
            assert 'data-ph="%s"' % phase["name"] in section
            assert "<code>%s</code>" % phase["name"] in section            # phase table
        assert section.count("<rect class=\"bar") == section.count("</title></rect>")   # a hover title per bar
        edges = schedule["critical_cycle"]["edges"]
        assert "window k+1" in section and section.count("<li><code>") == len(edges)
        # one traversal of the critical cycle: each step outlines its op once on its actor lane
        steps = re.findall(r'<(?:rect|path) class="(?:bar \w+|mk) crit"[^>]*><title>([^<]*) · actor ', section)
        assert sorted(steps) == sorted(edge["from"] for edge in edges)


def test_colours_follow_op_families_across_schedules(gemm, fa3_ws):
    page = swimlane.render_html([fa3_ws[1], gemm[1]])
    assert "<title>TileSight swimlanes</title>" in page and page.count("<button type=\"button\" aria-pressed") == 3

    def fill(section, phase):
        classes = set(re.findall(r'<rect class="bar (f\d+)[^"]*" data-ph="%s"' % phase, section))
        assert len(classes) == 1
        return classes.pop()

    fa3_best, fa3_worst, gemm_best = _sections(page)
    assert fill(fa3_best, "gemm_QK0") == fill(fa3_best, "gemm_QK2") == fill(fa3_worst, "gemm_QK1")
    assert fill(fa3_best, "gemm_QK0") != fill(fa3_best, "gemm_PV0")
    assert len({fill(gemm_best, "load_A"), fill(gemm_best, "load_B"), fill(gemm_best, "mma")}) == 3


def test_output_is_deterministic(gemm):
    program, data = gemm
    again = swimlane.swimlane_data(program, ARCH, context=CONTEXT)
    assert again == data
    assert swimlane.render_html(again, periods=4) == swimlane.render_html(data, periods=4)


def test_export_html_and_cli(tmp_path, gemm):
    program, data = gemm
    path = swimlane.export_html(str(tmp_path / "gemm.html"), program, ARCH, context=CONTEXT)
    with open(path, encoding="utf-8") as handle:
        assert handle.read() == swimlane.render_html(data)
    out = tmp_path / "cli.html"
    assert swimlane.main(["--example", "gemm_program", "--arch", "h200", "--kw", "m=256", "--kw", "n=256",
                          "--kw", "k=256", "--kw", "dtype=bf16", "-o", str(out)]) == 0
    page = out.read_text(encoding="utf-8")
    assert "gemm_program(m=256, n=256, k=256, dtype=&#x27;bf16&#x27;) on H200_SXM" in page
    assert 'data-ph="mma"' in page


def test_rejections(gemm):
    program, data = gemm
    with pytest.raises(ValueError, match="no constructive periodic witness"):
        swimlane.swimlane_data(program, ARCH, options=sight.Options(cache="fast", ii_mode="resource_ii"))
    with pytest.raises(ValueError, match="no schedule"):
        swimlane.render_html([])
    with pytest.raises(ValueError, match="periods"):
        swimlane.render_html(data, periods=0)
    with pytest.raises(TypeError):
        swimlane.render_html({"label": "neither data nor schedule"})
