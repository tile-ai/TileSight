from __future__ import annotations

import copy
import hashlib
import json
from collections import Counter
from pathlib import Path

import pytest

from tools.analyze_h200_direct_store_v4_1_confirmation import (
    _gpu_identity_gate,
    _provider,
    compose_cupti_kernel_s,
    paired_body_diagnostic,
    validate_executed_adapter_modules,
)
from tools.analyze_h200_transfer_p3_v4_domain_diagnostic import analyze
from tools.h200_direct_store_v4_1_inventory import (
    DOMAIN_DIAGNOSTIC_PATH,
    OLD_PACK_PATH,
    P3_REPORT_PATH,
    ROOT,
    build_v4_1_artifacts,
    match_support_candidate,
    portable_text_sha256,
    validate_frozen_admission,
    validate_frozen_model_pack,
    validate_v4_1_artifacts,
)
from tools.run_h200_direct_store_v4_1_confirmation import (
    _bind_compilation_source_identity,
)
from tools.tileops_cupti_validation import stable_json_digest


def _read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def artifacts() -> dict:
    return build_v4_1_artifacts()


def _stimulus_from_cell(
    region: dict, cell: dict, workload: list[int], grid: int
) -> dict:
    values = {
        name: predicate["value"] for name, predicate in region["predicates"].items()
    }
    values.update(zip(cell["workload_tuples"]["fields"], workload, strict=True))
    values["grid_ctas"] = grid
    return values


def test_support_candidate_contains_exactly_120_extension_points(
    artifacts: dict,
) -> None:
    candidate = artifacts["support_candidate"]
    observed = set()
    for region in candidate["regions"][1:]:
        for cell in region["workload_cells"]:
            for workload in cell["workload_tuples"]["values"]:
                for grid in cell["grid_ctas"]["values"]:
                    stimulus = _stimulus_from_cell(region, cell, workload, grid)
                    assert match_support_candidate(candidate, stimulus) == (
                        region["region_id"],
                        cell["cell_id"],
                    )
                    observed.add(stable_json_digest(stimulus))
    assert len(observed) == 120


def test_support_cells_do_not_cross_or_fill_domain_holes(artifacts: dict) -> None:
    candidate = artifacts["support_candidate"]
    for region in candidate["regions"][1:]:
        p3, fresh = region["workload_cells"]
        p3_with_fresh_grid = _stimulus_from_cell(
            region,
            p3,
            p3["workload_tuples"]["values"][0],
            fresh["grid_ctas"]["values"][0],
        )
        fresh_with_p3_grid = _stimulus_from_cell(
            region,
            fresh,
            fresh["workload_tuples"]["values"][0],
            p3["grid_ctas"]["values"][0],
        )
        assert match_support_candidate(candidate, p3_with_fresh_grid) is None
        assert match_support_candidate(candidate, fresh_with_p3_grid) is None

    template = _stimulus_from_cell(
        candidate["regions"][1],
        candidate["regions"][1]["workload_cells"][0],
        [2048, 512, 64],
        44,
    )
    for residency, threads in ((2, 8), (9, 128), (32, 128)):
        hole = {**template}
        hole["requested_resident_ctas_per_sm"] = residency
        hole["block_threads"] = threads
        hole["participating_threads"] = threads
        hole["max_accesses_per_thread"] = 512 // threads
        assert match_support_candidate(candidate, hole) is None


def test_baseline_rejects_non_write_non_disjoint_or_dependent_access(
    artifacts: dict,
) -> None:
    candidate = artifacts["support_candidate"]
    baseline = {
        "direction": "write",
        "coalescing_policy": "ideal_contiguous",
        "address_layout": "lane_major_contiguous_disjoint",
        "dependency_chain": "independent_accesses",
        "block_threads": 128,
        "requested_resident_ctas_per_sm": 2,
        "participating_threads": 128,
        "semantic_access_bytes": 4,
        "max_accesses_per_thread": 4,
        "total_logical_bytes_per_cta": 2048,
        "total_access_count": 512,
        "grid_ctas": 88,
    }
    assert match_support_candidate(candidate, baseline) == ("baseline-v4", None)
    for field, value in (
        ("direction", "read"),
        ("address_layout", "unknown"),
        ("dependency_chain", "dependent"),
    ):
        changed = {**baseline, field: value}
        assert match_support_candidate(candidate, changed) is None


@pytest.mark.parametrize(
    ("field", "value"),
    (
        ("direction", "read"),
        ("coalescing_policy", "not_coalesced"),
        ("address_layout", "unknown"),
        ("dependency_chain", "dependent"),
        ("block_threads", 9),
        ("requested_resident_ctas_per_sm", 2),
        ("participating_threads", 7),
        ("semantic_access_bytes", 8),
        ("total_logical_bytes_per_cta", 4097),
        ("total_access_count", 1025),
        ("max_accesses_per_thread", 129),
        ("grid_ctas", 46),
    ),
)
def test_extension_rejects_each_out_of_contract_field(
    artifacts: dict, field: str, value: object
) -> None:
    candidate = artifacts["support_candidate"]
    region = candidate["regions"][1]
    cell = region["workload_cells"][1]
    stimulus = _stimulus_from_cell(
        region, cell, cell["workload_tuples"]["values"][0], 45
    )
    stimulus[field] = value
    assert match_support_candidate(candidate, stimulus) is None


def test_frozen_inventories_and_cost_owners_are_complete(artifacts: dict) -> None:
    validate_v4_1_artifacts(artifacts)
    confirmation = artifacts["confirmation"]
    sentinel = artifacts["sentinel"]
    assert confirmation["case_count"] == 60
    assert sentinel["case_count"] == 5
    assert Counter(
        case["execution_assignment"]["gpu_label"] for case in confirmation["cases"]
    ) == Counter({"gpu_a": 30, "gpu_b": 30})
    quantities = [row["quantity"] for row in confirmation["cost_owner_matrix"]["rows"]]
    assert len(quantities) == len(set(quantities)) == 6
    assert confirmation["cost_owner_matrix"] == sentinel["cost_owner_matrix"]


def test_candidate_numeric_digest_and_source_hashes_are_bound(artifacts: dict) -> None:
    candidate = artifacts["support_candidate"]
    pack = _read(ROOT / OLD_PACK_PATH)
    numeric = {
        name: pack[name]
        for name in (
            "finite_acceptance",
            "local_completion",
            "resource_service",
            "phase_composition",
        )
    }
    assert candidate["numeric_model_digest"] == stable_json_digest(numeric)
    assert candidate["source"]["v4_pack_file_sha256"] == portable_text_sha256(
        ROOT / OLD_PACK_PATH
    )
    assert candidate["source"]["p3_report_file_sha256"] == portable_text_sha256(
        ROOT / P3_REPORT_PATH
    )
    assert candidate["source"]["domain_diagnostic_file_sha256"] == portable_text_sha256(
        ROOT / DOMAIN_DIAGNOSTIC_PATH
    )


def test_repository_text_hash_is_independent_of_platform_line_endings(
    tmp_path: Path,
) -> None:
    lf = tmp_path / "lf.json"
    crlf = tmp_path / "crlf.json"
    lf.write_bytes(b'{\n  "value": 1\n}\n')
    crlf.write_bytes(b'{\r\n  "value": 1\r\n}\r\n')
    assert portable_text_sha256(lf) == portable_text_sha256(crlf)


def test_compilation_evidence_preserves_raw_and_binds_canonical_source(
    tmp_path: Path,
) -> None:
    source = tmp_path / "source.cu"
    source.write_bytes(b"line1\r\nline2\r\n")
    raw_sha256 = hashlib.sha256(source.read_bytes()).hexdigest()
    compilation = {
        "schema_version": "h200-transfer-compilation/v1",
        "cuda_source_sha256": raw_sha256,
        "binary_sha256": "a" * 64,
        "sass_sha256": "b" * 64,
        "compilation_digest": "stale",
    }
    observed = _bind_compilation_source_identity(
        source=source, output_dir=tmp_path, compilation=compilation
    )
    preserved = tmp_path / observed["cuda_source_evidence_filename"]
    assert preserved.read_bytes() == source.read_bytes()
    assert observed["cuda_source_sha256"] == raw_sha256
    assert observed["cuda_source_canonical_sha256"] == portable_text_sha256(source)
    assert observed["compilation_digest"] == stable_json_digest(
        {key: value for key, value in observed.items() if key != "compilation_digest"}
    )


def test_candidate_provider_accepts_only_the_fresh_cell(artifacts: dict) -> None:
    pack = _read(ROOT / OLD_PACK_PATH)
    candidate = artifacts["support_candidate"]
    stimulus = artifacts["confirmation"]["cases"][0]["stimulus"]
    provider = _provider(stimulus, pack, candidate)
    provider._validate_domain(provider.bindings[0])

    crossed = copy.deepcopy(stimulus)
    crossed["grid_ctas"] = 44
    crossed_provider = _provider(crossed, pack, candidate)
    with pytest.raises(ValueError, match="non-confirmation workload"):
        crossed_provider._validate_domain(crossed_provider.bindings[0])


def test_frozen_pack_and_admission_reject_content_drift(
    artifacts: dict, tmp_path: Path
) -> None:
    manifest = artifacts["confirmation"]
    validate_frozen_model_pack(manifest, ROOT / OLD_PACK_PATH)
    admission_path = (
        ROOT
        / "docs/manifests/h200-admission-surface-analysis-v2-confirmed-20260904.json"
    )
    validate_frozen_admission(manifest, admission_path)

    changed_pack = _read(ROOT / OLD_PACK_PATH)
    changed_pack["local_completion"]["startup_cycles"] += 1
    changed_pack_path = tmp_path / "changed-pack.json"
    changed_pack_path.write_text(json.dumps(changed_pack), encoding="utf-8")
    with pytest.raises(ValueError, match="differs from preregistration"):
        validate_frozen_model_pack(manifest, changed_pack_path)

    changed_admission = _read(admission_path)
    changed_admission["model_revision"] = "changed"
    changed_admission_path = tmp_path / "changed-admission.json"
    changed_admission_path.write_text(json.dumps(changed_admission), encoding="utf-8")
    with pytest.raises(ValueError, match="differs from preregistration"):
        validate_frozen_admission(manifest, changed_admission_path)


def test_executed_adapter_modules_match_preregistered_repository(
    artifacts: dict,
) -> None:
    observed = validate_executed_adapter_modules(artifacts["confirmation"], root=ROOT)
    assert set(observed) == {
        "direct_access_cost",
        "work_cost_oracle",
        "work_component_router",
        "direct_access_contracts",
        "lowering_contracts",
        "adapter_contracts",
        "architecture_bridge",
    }
    with pytest.raises(ValueError, match="not preregistered path"):
        validate_executed_adapter_modules(artifacts["confirmation"], root=ROOT.parent)


def test_gpu_labels_require_distinct_stable_uuids() -> None:
    confirmation = [
        {"gpu_label": "gpu_a", "gpu_uuid": "A"},
        {"gpu_label": "gpu_b", "gpu_uuid": "B"},
    ]
    sentinel = [
        {"gpu_label": "gpu_a", "gpu_uuid": "A"},
        {"gpu_label": "gpu_b", "gpu_uuid": "B"},
    ]
    assert _gpu_identity_gate(confirmation, sentinel)[
        "labels_are_distinct_physical_gpus"
    ]
    with pytest.raises(ValueError, match="same physical GPU"):
        _gpu_identity_gate(
            [
                {"gpu_label": "gpu_a", "gpu_uuid": "A"},
                {"gpu_label": "gpu_b", "gpu_uuid": "A"},
            ],
            [
                {"gpu_label": "gpu_a", "gpu_uuid": "A"},
                {"gpu_label": "gpu_b", "gpu_uuid": "A"},
            ],
        )
    with pytest.raises(ValueError, match="multiple UUIDs"):
        _gpu_identity_gate(
            confirmation,
            [
                {"gpu_label": "gpu_a", "gpu_uuid": "C"},
                {"gpu_label": "gpu_b", "gpu_uuid": "B"},
            ],
        )


def test_kernel_composition_and_non_positive_paired_body_are_independent() -> None:
    assert (
        compose_cupti_kernel_s(body_s=2.0, admission_s=3.0, admission_enabled=True)
        == 5.0
    )
    assert (
        compose_cupti_kernel_s(body_s=2.0, admission_s=3.0, admission_enabled=False)
        == 2.0
    )
    diagnostic = paired_body_diagnostic(2.0, 0.0)
    assert diagnostic["paired_body_diagnostic_status"] == "non_positive_difference"
    assert "paired_signed_relative_error" not in diagnostic


def test_saved_domain_diagnostic_is_reproducible() -> None:
    saved_path = ROOT / DOMAIN_DIAGNOSTIC_PATH
    observed = analyze(
        formal_report_path=ROOT / P3_REPORT_PATH,
        model_pack_path=ROOT / OLD_PACK_PATH,
        admission_analysis_path=(
            ROOT
            / "docs/manifests/h200-admission-surface-analysis-v2-confirmed-20260904.json"
        ),
    )
    assert observed == _read(saved_path)
