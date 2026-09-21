"""Regression probes for numerical reports, cache counts and strict framing."""

from copy import deepcopy
from dataclasses import dataclass, replace
from types import SimpleNamespace as NS

import pytest

from tests.test_ncu_runtime import raw_csv, request
from tilesight_tilelang_runtime.associate import select_inputs
from tilesight_tilelang_runtime.comparison import environment_comparison, numerical_comparison
from tilesight_tilelang_runtime.contracts import digest, validate_request
from tilesight_tilelang_runtime.importer import import_csv, parse_csv
from tilesight_tilelang_runtime.metrics import BY_KEY
from tilesight_tilelang_runtime.report import build_report, export_report
from tilesight_for_tilelang.contracts.model_observation import ObservedCacheCounts, ObservedModelInputs, ObservedTraffic


def observation(tmp_path, values):
    path = tmp_path / "raw.csv"
    units = {"second": "second", "percent": "%", "count": "", "hertz": "Hz"}
    path.write_text(raw_csv([(0, BY_KEY[k].name, units.get(BY_KEY[k].unit, BY_KEY[k].unit), v) for k, v in values.items()]))
    return import_csv(path, request())


@pytest.mark.parametrize("tail", [
    '1,123,other_kernel,1,7,0,dram__bytes_read.sum,byte\n',
    '0,123,main_kernel,1,7,0,dram__bytes_read.sum,byte,1,extra\n',
    '0,123,main_kernel,1,7,0,dram__bytes_read.sum\n',
    '"0,123,main_kernel\n',
    '==PROF== framed footer\n0,123,main_kernel,1,7,0,dram__bytes_read.sum,byte,1\n',
    'unframed natural language footer\n',
])
def test_malformed_long_table_never_silently_discards_records(tail):
    with pytest.raises(ValueError, match="structural error"):
        parse_csv(raw_csv([(0, "dram__bytes_read.sum", "byte", 64)]) + tail)


def test_wide_units_and_footer_boundaries():
    header = "ID,Process ID,Kernel Name,Context,Stream,Device,dram__bytes_read.sum\n"
    units = ",,,,,,byte\n"
    record = "0,123,main_kernel,1,7,0,64\n"
    assert parse_csv(header + units + record + "\n==PROF== footer\n")[1]["dram__bytes_read.sum"] == ("64", "byte")
    for data in (",,,,,byte\n" + record, units + record + "1,123,second_kernel,1,7,0\n", units + record + ",,,,,,byte\n"):
        with pytest.raises(ValueError, match="structural error"):
            parse_csv(header + data)
    with pytest.raises(ValueError, match="unit row"):
        parse_csv(header + ",123,,,,,byte\n" + record)


def test_diagnostics_respond_to_numbers_and_keep_bounds(tmp_path):
    low = observation(tmp_path, {"tensor_utilization_pct": 1, "dram_bandwidth_pct": 1, "stall_barrier_pct": 1,
        "global_read_sectors": 100, "l1tex_read_hit_sectors": 90, "global_read_requests": 100,
        "sm_active_cycles_min": 99, "sm_active_cycles_max": 101, "sm_active_cycles_avg": 100})
    high = deepcopy(low)
    for key in ("tensor_utilization_pct", "dram_bandwidth_pct", "stall_barrier_pct"):
        high["metrics"][key]["value"] = 99
    high["metrics"]["l1tex_read_hit_sectors"]["value"] = 1
    high["metrics"]["sm_active_cycles_min"]["value"] = 1
    low_report, high_report = build_report(low), build_report(high)
    assert low_report["questions"] != high_report["questions"]
    questions = {q["id"]: q for q in high_report["questions"]}
    assert all(questions[k]["status"] == "diagnostic_hint" for k in ("pipeline", "cache", "imbalance"))
    assert questions["overlap"]["status"] == "insufficient_evidence"
    assert questions["model_bias"]["status"] == "not_compared"
    assert all(r["threshold_source"] for r in questions["pipeline"]["rules"])
    overridden = build_report(high, thresholds={"utilization_pct": 100, "stall_pct": 100})
    assert overridden["questions"][0]["status"] == "not_triggered"
    high["metrics"]["l1tex_read_hit_sectors"]["value"] = 101
    assert build_report(high)["questions"][2]["status"] == "invalid_evidence"
    html = export_report(high_report, tmp_path / "report")
    assert "<details>" in html.read_text(encoding="utf8")
    assert "rules" in (html.parent / "questions.csv").read_text(encoding="utf8")
    with pytest.raises(ValueError, match="threshold"):
        build_report(high, thresholds={"utilization_pct": float("inf")})


def make_joint(obs):
    manifest = {"source_identity": {"source": "test"}, "stable_source_digest": "source", "stable_context_digest": "context"}
    obs["request"]["source_manifest"] = manifest
    obs["request_digest"] = digest(obs["request"])
    return {"source_manifest": deepcopy(manifest), "observed_model_inputs": {"observation_digest": digest(obs)},
        "baseline": {"results": {"kernel_body_latency": {"seconds": 2e-6}}}, "joint": {"kernel_body_latency_s": 3e-6, "memory_cost": {}},
        "comparison_eligibility": environment_comparison(obs)}


def test_signed_differences_independent_of_environment_but_not_source_scope(tmp_path):
    obs = observation(tmp_path, {"duration_s": 1e-6, "sm_count": 132, "sm_frequency_hz": 1.5e9})
    joint = make_joint(obs)
    result = build_report(obs, joint)["comparison"]
    assert result["baseline_relative_difference"] == 1
    assert result["joint_relative_difference"] == pytest.approx(2)
    assert result["environment"]["status"] == "unknown"
    assert result["accuracy_assessment"] == "not_assessed"
    for scope in ("session", "cpu_wall"):
        changed = deepcopy(obs)
        changed["timing_scope"] = scope
        assert numerical_comparison(changed, joint)["joint_relative_difference"] is None
    changed_joint = deepcopy(joint)
    changed_joint["source_manifest"]["stable_context_digest"] = "other"
    assert numerical_comparison(obs, changed_joint)["joint_relative_difference"] is None
    changed = deepcopy(obs)
    changed["request"]["timing_scope"] = "session"
    assert numerical_comparison(changed, joint)["joint_relative_difference"] is None
    changed_joint = deepcopy(joint)
    changed_joint["baseline"]["results"]["kernel_body_latency"]["timing_scope"] = "wall_time"
    assert numerical_comparison(obs, changed_joint)["joint_relative_difference"] is None
    obs["metrics"]["duration_s"]["value"] = 0
    assert numerical_comparison(obs, joint)["joint_relative_difference"] is None
    obs["metrics"]["duration_s"].update(value=None, status="missing")
    assert numerical_comparison(obs, joint)["joint_relative_difference"] is None


def test_environment_three_states_and_explicit_tolerance(tmp_path):
    obs = observation(tmp_path, {"duration_s": 1e-6, "sm_count": 132, "sm_frequency_hz": 1.5e9})
    joint = make_joint(obs)
    obs["provenance"]["driver_receipt"] = {"device_name": "NVIDIA H200"}
    reference = {"source": "test fixture reference, not a real calibration", "device_name": "NVIDIA H200", "sm_count": 132,
        "sm_frequency_hz": 1.5e9, "source_identity": obs["request"]["source_manifest"]["source_identity"], "capture": dict(obs["request"]["capture"])}
    matched = environment_comparison(obs, reference, nominal_sm_hz=1.73e9)
    assert matched["status"] == "matched"  # nominal configured max_freq is not calibration frequency
    mismatched = environment_comparison(obs, {**reference, "sm_count": 120})
    assert mismatched["status"] == "mismatched"
    assert environment_comparison(obs, {"source": "partial reference"})["status"] == "unknown"
    joint["comparison_eligibility"] = mismatched
    assert numerical_comparison(obs, joint)["joint_relative_difference"] == pytest.approx(2)
    joint["comparison_eligibility"] = environment_comparison(obs, {**reference, "relative_difference_tolerance": 0.1})
    assert numerical_comparison(obs, joint)["accuracy_assessment"] == "outside_explicit_tolerance"
    joint["comparison_eligibility"] = {"eligible": False, "nominal_sm_hz": 1.73e9, "reasons": ["legacy policy"]}
    assert numerical_comparison(obs, joint)["environment"]["status"] == "unknown"


def test_baseline_flow_requires_identical_access_and_occurrence_scope(tmp_path):
    obs = observation(tmp_path, {"duration_s": 1e-6})
    joint = make_joint(obs)
    group = {"status": "applied", "owner": "l2/read/all", "scope": "kernel l2/read/all set",
        "observation": {"bytes": 200}, "members": [{"access_ids": ["a"], "phase_id": "p", "occurrences": 10}]}
    joint["joint"]["memory_cost"]["observed_demand_evidence"] = [group]
    cache = {"semantic_access_ids": ["a"], "phase_id": "p", "request_count": 10, "transport": "coalesced_ldst", "l2_bytes_per_phase_occurrence": 10}
    joint["baseline_memory"] = {"phases": [{"cache_accesses": [cache]}]}
    rule = lambda: next(r for r in build_report(obs, joint)["questions"][1]["rules"] if r["rule_id"].startswith("baseline_flow"))
    assert rule()["status"] == "observed_difference" and rule()["value"] == 2
    cache["request_count"] = 20
    assert rule()["status"] == "insufficient_evidence"
    cache["request_count"] = 10
    group["observation"]["bytes"] = 100
    assert rule()["status"] == "not_triggered"


def test_cache_count_contract_and_single_owner():
    cache = ObservedCacheCounts("counts", 20, 100, "hit", "total")
    assert cache.bytes == 2560
    direct = ObservedTraffic("direct", "l2", "read", "all", 3000, "l2", 3000, "byte")
    for counts, traffic in (((cache, cache), ()), ((cache,), (direct,))):
        with pytest.raises(ValueError, match="one observation owner"):
            ObservedModelInputs("s", "c", "o", traffic=traffic, cache_counts=counts)
    for hit, total in ((101, 100), (0, 0), (-1, 100)):
        with pytest.raises(ValueError, match="cache count"):
            replace(cache, hit_sectors=hit, total_sectors=total)


def test_cache_count_allocation_conserves_complete_lsu_set_excludes_tma_and_rejects_unknown(monkeypatch):
    from tilesight_for_tilelang.model.backends.tilesight import observed_inputs as module
    from tilesight_for_tilelang.model.graph import synchronization
    @dataclass(frozen=True)
    class Source:
        bundle: object
        observed_inputs: object
    cache = ObservedCacheCounts("counts", 20, 100, "hit", "total")
    inputs = ObservedModelInputs("s", "c", "o", cache_counts=(cache,))
    accesses = [NS(id=k, buffer_id="g", access_kind="read", requested_transport=t) for k, t in (("a", "vector_ldst"), ("b", "scalar_ldst"), ("t", "tma"))]
    semantic = NS(accesses=accesses, buffers=[NS(id="g", scope="global")], calls=[], operations=[])
    source = Source(NS(semantic=semantic), inputs)
    monkeypatch.setattr(module, "validate_source", lambda s: s.observed_inputs)
    monkeypatch.setattr(synchronization, "periodic_source_context_digest", lambda *a: "c")
    records = [NS(semantic_access_ids=(key,), transport=path, request_count=count, phase_id=key, l2_bytes_per_phase_occurrence=10) for key, path, count in (("a", "coalesced_ldst", 10), ("b", "coalesced_ldst", 30), ("t", "tma", 20))]
    work = NS(multiplicity=NS(entries=[]))
    deltas, evidence = module.select_memory_demands(source, records, work, {}, {}, {})
    assert evidence[0]["allocated_total_bytes"] == 2560
    assert [m["adopted_kernel_bytes"] for m in evidence[0]["members"]] == [640, 1920]
    assert set(deltas) == {("a", "l2"), ("b", "l2")}
    assert evidence[0]["excluded_paths"][0]["access_id"] == "t"
    accesses[1].requested_transport = None  # default coalesced label is NOT proof
    deltas, evidence = module.select_memory_demands(source, records, work, {}, {}, {})
    assert not deltas and evidence[0]["reason"] == "unclassified_global_read_counter_contributor"
    accesses[1].requested_transport = "scalar_ldst"
    records[0].semantic_access_ids = ("a", "t")
    deltas, evidence = module.select_memory_demands(source, records[:2], work, {}, {}, {})
    assert not deltas and evidence[0]["reason"] == "cache_record_merges_counter_paths"


def test_selection_direct_precedence_and_explicit_not_requested(tmp_path):
    values = {**{f"{kind}_{axis}": 1 for kind in ("grid", "block", "cluster") for axis in "xyz"},
        **{f"cta_limit_{kind}": 1 for kind in ("blocks", "registers", "shared_mem", "warps")},
        "sm_count": 132, "global_read_sectors": 100, "l1tex_read_hit_sectors": 20,
        "local_read_sectors": 0, "local_write_sectors": 0, "atomic_sectors": 0, "l2_read_sectors": 100}
    obs = observation(tmp_path, values)
    from tests.test_manifest_contracts import manifest_v4
    from tilesight_tilelang_runtime.source_identity import compiled_driver_options, receipt_identity_fields
    manifest = manifest_v4()
    manifest["block"] = [1, 1, 1]
    obs["request"]["target"]["symbol"] = manifest["device_kernel"]
    obs["request"]["source_manifest"] = manifest
    obs["request_digest"] = digest(obs["request"])
    obs["provenance"]["driver_receipt"] = {**receipt_identity_fields(manifest), "device_uuid": "GPU-test", "device_name": "NVIDIA H200",
        "runtime_compile_options": compiled_driver_options(manifest), "runtime_compiler_identity": manifest["compile_identity"]["compiler"],
        "source_identity": manifest["source_identity"], "warmup": 5, "target_calls": 1}
    inputs, _ = select_inputs(obs, manifest, model_source_digest="s", model_context_digest="c")
    assert inputs.traffic and not inputs.cache_counts
    obs["metrics"]["l2_read_sectors"].update(status="missing", value=None)
    inputs, _ = select_inputs(obs, manifest, model_source_digest="s", model_context_digest="c")
    assert len(inputs.cache_counts) == 1
    obs["metrics"]["global_read_sectors"]["path"] = "tma"
    assert not select_inputs(obs, manifest, model_source_digest="s", model_context_digest="c")[0].cache_counts
    req = request()
    req["metric_keys"] = ["dram_read_bytes"]
    validate_request(req)
    req["metric_keys"] = ["unknown"]
    with pytest.raises(ValueError, match="metric_keys"):
        validate_request(req)
