"""Analyze the frozen H200 admission/body additivity v2 validation."""

from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import math
import random
import statistics
import subprocess
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

if __package__:
    from tools.analyze_h200_admission_v2 import _capacity_features
    from tools.h200_admission_additivity_v2 import (
        _source_tree_sha256,
        validate_additivity_v2_manifest,
    )
    from tools.run_h200_admission_additivity_v2 import (
        STORE_SYMBOLS,
        ZERO_SYMBOL,
        _expected_order,
        _same_physical_launch,
        _trace_order,
        _validate_metadata,
    )
    from tools.tileops_cupti_validation import (
        file_sha256,
        read_cupti_kernel_statistics,
        stable_json_digest,
    )
else:
    from analyze_h200_admission_v2 import _capacity_features
    from h200_admission_additivity_v2 import (
        _source_tree_sha256,
        validate_additivity_v2_manifest,
    )
    from run_h200_admission_additivity_v2 import (
        STORE_SYMBOLS,
        ZERO_SYMBOL,
        _expected_order,
        _same_physical_launch,
        _trace_order,
        _validate_metadata,
    )
    from tileops_cupti_validation import (
        file_sha256,
        read_cupti_kernel_statistics,
        stable_json_digest,
    )


def _read(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError(f"JSON root must be an object: {path}")
    return value


def _write(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def _validate_frozen_programs(
    *,
    manifest: Mapping[str, Any],
    cuda_source: Path,
    runner: Path,
    analyzer: Path,
) -> None:
    source = manifest["source_contract"]
    expected = {
        "capture CUDA source": (cuda_source, source["capture_cuda_source_sha256"]),
        "capture runner": (runner, source["capture_runner_sha256"]),
        "analysis program": (analyzer, source["analysis_program_sha256"]),
    }
    for name, (path, digest) in expected.items():
        if not path.is_file() or file_sha256(path) != digest:
            raise ValueError(f"{name} differs from frozen manifest")


def _percentile(values: Sequence[float], probability: float) -> float:
    """Frozen type-7/linear percentile."""
    if not values or not 0.0 <= probability <= 1.0:
        raise ValueError("percentile requires values and p in [0, 1]")
    ordered = sorted(float(item) for item in values)
    coordinate = (len(ordered) - 1) * probability
    left = math.floor(coordinate)
    fraction = coordinate - left
    right = min(left + 1, len(ordered) - 1)
    return ordered[left] + fraction * (ordered[right] - ordered[left])


def _sealed(value: Mapping[str, Any], digest_field: str) -> None:
    declared = value.get(digest_field)
    payload = {name: item for name, item in value.items() if name != digest_field}
    if declared != stable_json_digest(payload):
        raise ValueError(f"{digest_field} mismatch")


def _validate_profile(path: Path, source: Mapping[str, Any]) -> dict[str, Any]:
    body = path.read_bytes()
    if hashlib.sha256(body).hexdigest() != source["work_cost_profile_sha256"]:
        raise ValueError("work cost profile file SHA differs from frozen manifest")
    value = json.loads(body.decode("utf-8"))
    if value.get("profile_id") != source["work_cost_profile_id"]:
        raise ValueError("work cost profile ID differs from frozen manifest")
    if value.get("profile_digest") != source["work_cost_profile_digest"]:
        raise ValueError("work cost profile digest differs from frozen manifest")
    _sealed(value, "profile_digest")
    return value


def _git_revision(path: Path) -> tuple[str, bool]:
    revision = subprocess.run(
        ["git", "-C", str(path), "rev-parse", "HEAD"],
        check=False,
        capture_output=True,
        text=True,
    )
    status = subprocess.run(
        ["git", "-C", str(path), "status", "--porcelain"],
        check=False,
        capture_output=True,
        text=True,
    )
    if revision.returncode != 0 or status.returncode != 0:
        raise ValueError("TileSight source root is not a readable git checkout")
    return revision.stdout.strip(), not bool(status.stdout.strip())


def _require_module_below(module: Any, root: Path, label: str) -> str:
    location = Path(inspect.getfile(module)).resolve()
    try:
        location.relative_to(root.resolve())
    except ValueError as error:
        raise ValueError(f"imported {label} is outside its frozen source root") from error
    return location.as_posix()


def _admission_models(
    admission: Mapping[str, Any], manifest: Mapping[str, Any]
) -> dict[tuple[int, int], dict[str, float]]:
    if admission.get("schema_version") != "h200-admission-surface-analysis/v2":
        raise ValueError("additivity v2 requires admission analysis v2")
    _sealed(admission, "analysis_digest")
    source = manifest["source_contract"]
    if admission["analysis_digest"] != source["admission_confirmation_analysis_digest"]:
        raise ValueError("admission analysis differs from frozen manifest")
    if admission.get("model_revision") != source["admission_model_revision"]:
        raise ValueError("admission model revision differs from frozen manifest")
    if admission.get("target") != manifest.get("target"):
        raise ValueError("admission target differs from additivity target")
    if not admission.get("gate", {}).get("all_acceptance_checks_passed"):
        raise ValueError("admission acceptance Gate has not passed")
    models = {}
    for item in admission.get("domains", []):
        if item.get("status") != "fitted":
            raise ValueError("admission contains an unfitted physical domain")
        domain = item["domain"]
        key = (
            int(domain["resident_ctas_per_sm"]),
            int(domain["threads_per_cta"]),
        )
        if key in models:
            raise ValueError("admission contains a duplicate physical domain")
        models[key] = {
            name: float(item["coefficients_s"][name])
            for name in ("intercept", "equivalent_capacity_waves", "underfilled_amount")
        }
    expected = {
        (
            int(item["resident_ctas_per_sm"]),
            int(item["threads_per_cta"]),
        )
        for item in manifest["design"]["observed_residency_thread_pairs"]
    }
    if set(models) != expected:
        raise ValueError("admission physical domains do not cover frozen inventory")
    return models


def _case_pairs(manifest: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    pairs: dict[str, dict[str, Any]] = {}
    for case in manifest["cases"]:
        pair = pairs.setdefault(str(case["pair_id"]), {})
        role = "zero" if case["parameters"]["body"] == "zero_semantic_work" else "nonzero"
        if role in pair:
            raise ValueError("manifest pair contains duplicate body role")
        pair[role] = case
    if len(pairs) != manifest["pair_count"] or any(
        set(pair) != {"zero", "nonzero"} for pair in pairs.values()
    ):
        raise ValueError("manifest additivity pairs are incomplete")
    return pairs


def _validate_measurement(
    result: Mapping[str, Any], *, repetitions: int
) -> None:
    for name in ("zero_measurement", "nonzero_measurement"):
        measurement = result.get(name)
        if (
            not isinstance(measurement, Mapping)
            or measurement.get("instances") != repetitions
            or not isinstance(measurement.get("durations_s"), list)
            or len(measurement["durations_s"]) != repetitions
            or not all(
                isinstance(item, (int, float)) and math.isfinite(item) and item > 0
                for item in measurement["durations_s"]
            )
        ):
            raise ValueError("additivity result has incomplete CUPTI measurements")
        expected_median = statistics.median(measurement["durations_s"])
        if not math.isclose(
            float(measurement["median_s"]),
            expected_median,
            rel_tol=0.0,
            abs_tol=1e-18,
        ):
            raise ValueError("additivity result CUPTI median drifted")
    tuples = result.get("raw_observation_tuples")
    if not isinstance(tuples, list) or len(tuples) != repetitions:
        raise ValueError("additivity result raw tuple count drifted")
    zero = result["zero_measurement"]["durations_s"]
    nonzero = result["nonzero_measurement"]["durations_s"]
    expected = [
        {
            "repetition": index,
            "zero_activity_s": zero[index],
            "nonzero_activity_s": nonzero[index],
        }
        for index in range(repetitions)
    ]
    if tuples != expected:
        raise ValueError("additivity raw tuples are not bound to CUPTI sample order")


def _load_results(
    *,
    manifest_path: Path,
    manifest: Mapping[str, Any],
    index_paths: Sequence[Path],
    cuda_source: Path,
    runner: Path,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    pairs = _case_pairs(manifest)
    results: dict[str, dict[str, Any]] = {}
    sources = []
    repetitions = int(manifest["capture_contract"]["measurement_repetitions"])
    for index_path in index_paths:
        index = _read(index_path)
        if index.get("schema_version") != "h200-admission-additivity-index/v2":
            raise ValueError("unexpected additivity result index schema")
        _sealed(index, "index_digest")
        rows = index.get("results")
        if (
            index.get("complete") is not True
            or not isinstance(rows, list)
            or index.get("expected_pair_count") != len(rows)
            or index.get("completed_pair_count") != len(rows)
        ):
            raise ValueError("additivity result index is incomplete")
        run_path = index_path.parent / "run-identity.json"
        compilation_path = index_path.parent / "compilation.json"
        run = _read(run_path)
        compilation = _read(compilation_path)
        if run.get("schema_version") != "h200-admission-additivity-run/v2":
            raise ValueError("unexpected additivity run identity schema")
        if (
            compilation.get("schema_version")
            != "h200-admission-additivity-compilation/v2"
        ):
            raise ValueError("unexpected additivity compilation schema")
        _sealed(run, "run_identity_digest")
        _sealed(compilation, "compilation_digest")
        if run.get("split_inventory_digest") != manifest["inventory_digest"]:
            raise ValueError("run identity uses a different frozen inventory")
        if run.get("split_manifest_sha256") != file_sha256(manifest_path):
            raise ValueError("run identity manifest bytes differ")
        if run.get("target") != manifest["target"]:
            raise ValueError("run identity target differs")
        if run.get("cuda_source_sha256") != file_sha256(cuda_source):
            raise ValueError("run identity CUDA source differs")
        if run.get("runner_sha256") != file_sha256(runner):
            raise ValueError("run identity runner differs")
        if run.get("compilation_digest") != compilation["compilation_digest"]:
            raise ValueError("run identity compilation differs")
        if compilation.get("cuda_source_sha256") != file_sha256(cuda_source):
            raise ValueError("compilation CUDA source differs")
        binary_path = index_path.parent / "h200-admission-additivity-v2-control"
        sass_path = index_path.parent / "h200-admission-additivity-v2-control.sass"
        if (
            not binary_path.is_file()
            or compilation.get("binary_sha256") != file_sha256(binary_path)
        ):
            raise ValueError("compiled additivity binary evidence differs")
        if (
            not sass_path.is_file()
            or compilation.get("sass_sha256") != file_sha256(sass_path)
        ):
            raise ValueError("compiled additivity SASS evidence differs")
        store_sass_facts = compilation.get("store_sass_facts", {})
        expected_store_facts = {
            str(payload): {
                "symbol": STORE_SYMBOLS[payload],
                "has_global_store": True,
                "has_undeclared_load_tma_atomic": False,
            }
            for payload in STORE_SYMBOLS
        }
        if (
            compilation.get("zero_work_sass_has_data_memory_instruction") is not False
            or compilation.get("source_lane_major_formula_verified") is not True
            or store_sass_facts != expected_store_facts
        ):
            raise ValueError("compiled additivity semantic/SASS gates are incomplete")
        if run.get("capture_contract") != manifest["capture_contract"]:
            raise ValueError("run capture contract differs")
        if run.get("memory_contract") != manifest["memory_contract"]:
            raise ValueError("run memory contract differs")
        if run.get("pair_ids") != [item["pair_id"] for item in rows]:
            raise ValueError("run identity pair order differs from result index")
        for result in rows:
            _sealed(result, "result_digest")
            if result.get("schema_version") != "h200-admission-additivity-result/v2":
                raise ValueError("unexpected additivity result schema")
            if result.get("status") != "comparable":
                raise ValueError("additivity result is not comparable")
            pair_id = str(result["pair_id"])
            if pair_id not in pairs or pair_id in results:
                raise ValueError("additivity result pair is unknown or duplicated")
            pair = pairs[pair_id]
            expected_cases = {
                role: {
                    "case_id": pair[role]["case_id"],
                    "case_spec_digest": pair[role]["case_spec_digest"],
                }
                for role in ("zero", "nonzero")
            }
            if result.get("body_cases") != expected_cases:
                raise ValueError("additivity result case identity drifted")
            if result.get("parameters") != pair["nonzero"]["parameters"]:
                raise ValueError("additivity result parameters drifted")
            if result.get("run_identity_digest") != run["run_identity_digest"]:
                raise ValueError("additivity result run identity drifted")
            if result.get("gpu_uuid") != run["gpu_uuid"]:
                raise ValueError("additivity result GPU identity drifted")
            _validate_measurement(result, repetitions=repetitions)
            pair_dir = index_path.parent / pair_id.replace(".", "-")
            result_path = pair_dir / "result.json"
            try:
                persisted_result = _read(result_path)
            except (FileNotFoundError, json.JSONDecodeError, TypeError) as error:
                raise ValueError("pair result.json is missing or invalid") from error
            if persisted_result != result:
                raise ValueError("pair result.json differs from sealed index row")
            artifact_names = {
                "nsys_report": "capture.nsys-rep",
                "metadata": "metadata.json",
                "summary": "kernel-summary.csv",
                "trace": "kernel-trace.csv",
                "gpu_monitor": "gpu-monitor.json",
            }
            inventory = result.get("artifact_sha256")
            if not isinstance(inventory, Mapping) or set(inventory) != set(
                artifact_names
            ):
                raise ValueError("pair raw artifact inventory is incomplete")
            for role, filename in artifact_names.items():
                path = pair_dir / filename
                if not path.is_file() or inventory[role] != file_sha256(path):
                    raise ValueError(f"pair raw artifact differs: {role}")

            metadata = _read(pair_dir / "metadata.json")
            _validate_metadata(metadata, parameters=result["parameters"], manifest=manifest)
            monitor = _read(pair_dir / "gpu-monitor.json")
            if monitor.get("schema_version") != "h200-calibration-gpu-monitor/v1":
                raise ValueError("unexpected GPU monitor schema")
            _sealed(monitor, "monitor_digest")
            samples = monitor.get("samples")
            target = manifest["target"]
            expected_uuid = result["gpu_uuid"]
            state_valid = isinstance(samples, list) and bool(samples) and all(
                isinstance(sample, Mapping)
                and isinstance(sample.get("gpu_state"), Mapping)
                and sample["gpu_state"].get("uuid") == expected_uuid
                and sample["gpu_state"].get("name") == target["gpu"]
                and int(sample["gpu_state"].get("clocks.current.sm", -1))
                == int(target["sm_clock_mhz"])
                and int(sample["gpu_state"].get("clocks.current.memory", -1))
                == int(target["memory_clock_mhz"])
                for sample in samples
            )
            if (
                not isinstance(samples, list)
                or not samples
                or any(sample.get("foreign_compute_pids") for sample in samples)
                or not all(sample.get("clock_valid") is True for sample in samples)
                or not state_valid
            ):
                raise ValueError("GPU isolation/clock monitor evidence is incomplete")
            summary_path = pair_dir / "kernel-summary.csv"
            trace_path = pair_dir / "kernel-trace.csv"
            payload = int(result["parameters"]["payload_bytes_per_cta"])
            store_symbol = STORE_SYMBOLS[payload]
            zero_statistics = read_cupti_kernel_statistics(
                summary_path,
                trace_path,
                expected_instances=repetitions,
                expected_kernel_name=ZERO_SYMBOL,
            )
            nonzero_statistics = read_cupti_kernel_statistics(
                summary_path,
                trace_path,
                expected_instances=repetitions,
                expected_kernel_name=store_symbol,
            )
            normalize = lambda value: json.loads(json.dumps(asdict(value)))
            if normalize(zero_statistics) != result["zero_measurement"]:
                raise ValueError("zero CUPTI statistics differ from raw trace")
            if normalize(nonzero_statistics) != result["nonzero_measurement"]:
                raise ValueError("nonzero CUPTI statistics differ from raw trace")
            if _trace_order(trace_path, {ZERO_SYMBOL, store_symbol}) != _expected_order(
                repetitions, store_symbol
            ):
                raise ValueError("raw CUPTI trace differs from frozen AB/BA order")
            if not _same_physical_launch(
                dict(zero_statistics.launch_signature),
                dict(nonzero_statistics.launch_signature),
            ):
                raise ValueError("raw CUPTI zero/store launch signatures differ")
            results[pair_id] = dict(result)
        sources.append(
            {
                "index_path": index_path.as_posix(),
                "index_sha256": file_sha256(index_path),
                "index_digest": index["index_digest"],
                "run_identity_path": run_path.as_posix(),
                "run_identity_sha256": file_sha256(run_path),
                "run_identity_digest": run["run_identity_digest"],
                "compilation_path": compilation_path.as_posix(),
                "compilation_sha256": file_sha256(compilation_path),
                "compilation_digest": compilation["compilation_digest"],
                "binary_path": binary_path.as_posix(),
                "binary_sha256": file_sha256(binary_path),
                "sass_path": sass_path.as_posix(),
                "sass_sha256": file_sha256(sass_path),
            }
        )
    if set(results) != set(pairs):
        raise ValueError("result indexes do not exactly cover frozen additivity pairs")
    return [results[name] for name in sorted(results)], sorted(
        sources, key=lambda item: item["index_sha256"]
    )


class TileSightCoalescedStoreModeler:
    """Build the reviewed transfer Work and call official TileSight model_native."""

    def __init__(
        self,
        *,
        tilesight_source_root: Path,
        adapter_source_root: Path,
        profile_path: Path,
        manifest: Mapping[str, Any],
    ) -> None:
        source = manifest["source_contract"]
        revision, clean = _git_revision(tilesight_source_root)
        if revision != source["tilesight_revision"] or not clean:
            raise ValueError("TileSight checkout differs from frozen clean revision")
        _validate_profile(profile_path, source)
        source_root = tilesight_source_root.resolve()
        adapter_root = adapter_source_root.resolve()
        adapter_model_root = adapter_root / source["adapter_model_source_path"]
        if _source_tree_sha256(adapter_model_root) != source[
            "adapter_model_source_tree_sha256"
        ]:
            raise ValueError("adapter model source tree differs from frozen manifest")
        sys.path.insert(0, str(source_root))

        import tilesight
        from tilesight import tilesight_new_api

        import tilesight_for_tilelang
        import tilesight_for_tilelang.architecture as adapter_architecture
        import tilesight_for_tilelang.lowering.contracts as adapter_contracts
        import tilesight_for_tilelang.lowering.costs as adapter_costs
        from tilesight_for_tilelang.architecture import make_tilesight_arch
        from tilesight_for_tilelang.lowering.costs import (
            WorkCostEnvironment,
            load_work_cost_profile,
        )

        self.profile = load_work_cost_profile(profile_path)
        self.environment = WorkCostEnvironment(
            target_arch=str(manifest["target"]["architecture"]),
            gpu_name=str(manifest["target"]["gpu"]),
            sm_clock_mhz=int(manifest["target"]["sm_clock_mhz"]),
            clock_lock_state="locked",
            physical_sm_count=int(manifest["target"]["sm_count"]),
            tilelang_version="0.1.12",
        )
        self.arch = make_tilesight_arch("h200", "microbench")
        self.source_root = source_root
        self.source_revision = revision
        self.profile_path = profile_path.resolve()
        self.manifest = manifest
        self.adapter_root = adapter_root
        self.adapter_source_tree_sha256 = _source_tree_sha256(adapter_model_root)
        self.module_paths = {
            "tilesight": _require_module_below(tilesight, source_root, "tilesight"),
            "tilesight_new_api": _require_module_below(
                tilesight_new_api, source_root, "tilesight.tilesight_new_api"
            ),
            "adapter": _require_module_below(
                tilesight_for_tilelang, adapter_model_root, "tilesight_for_tilelang"
            ),
            "adapter_costs": _require_module_below(
                adapter_costs, adapter_model_root, source["work_cost_oracle_module"]
            ),
            "adapter_architecture": _require_module_below(
                adapter_architecture,
                adapter_model_root,
                "tilesight_for_tilelang.architecture",
            ),
            "adapter_contracts": _require_module_below(
                adapter_contracts,
                adapter_model_root,
                "tilesight_for_tilelang.lowering.contracts",
            ),
        }
        if (
            adapter_costs.TileLangWorkloadCostOracle.__module__
            != source["work_cost_oracle_module"]
        ):
            raise ValueError("imported Work cost oracle module identity drifted")

    def __call__(self, parameters: Mapping[str, Any]) -> dict[str, Any]:
        from tilesight.tilesight_new_api import (
            ActorIR,
            ExecutionDomain,
            KernelIR,
            LaunchIR,
            LoopRegion,
            NativeModelOptions,
            PeriodicAxisIR,
            PeriodicLoopIR,
            Phase,
            PhaseRegion,
            Work,
            model_native,
        )

        from tilesight_for_tilelang.lowering.contracts import CalibrationRequirement
        from tilesight_for_tilelang.lowering.costs import TileLangWorkloadCostOracle

        grid = int(parameters["active_ctas"])
        threads = int(parameters["threads_per_cta"])
        residency = int(parameters["requested_resident_ctas_per_sm"])
        payload = int(parameters["payload_bytes_per_cta"])
        key = {
            "tl.work.kind": "transfer",
            "tl.work.flops": 0,
            "tl.work.bytes": payload,
            "tl.work.engine": "copy",
            "tl.work.source_scope": "fragment",
            "tl.work.target_scope": "global",
            "tl.work.request_bytes": payload,
            "tl.work.dtype": "int32",
            "tl.topology.semantic_threads": threads,
            "tl.topology.pipeline_stages": 1,
            "tl.topology.dependency_pattern": "acyclic",
        }
        requirement = CalibrationRequirement(
            phase_id="coalesced_store",
            component_id="tilelang.transfer.copy.v1",
            calibration_key_fields=key,
            logical_resources=("memory_copy",),
            context_fields=(
                "physical_sm_count",
                "active_physical_sms",
                "wave_kind",
                "logical_slot_count",
                "active_logical_slots",
                "resident_work_units_per_slot",
                "work_units",
                "topology",
            ),
        )
        work = Work(
            "transfer",
            bytes=payload,
            attrs=tuple(
                (name, value)
                for name, value in key.items()
                if name.startswith("tl.work.")
                and name not in {"tl.work.kind", "tl.work.flops", "tl.work.bytes"}
            ),
        )
        owner = "coalesced-store-loop"
        phase = Phase("coalesced_store", "cta", owner, work)
        actor = ActorIR(
            "cta",
            None,
            (phase,),
            execution_scope="cta",
            execution_domain=ExecutionDomain(
                "cta", 1, threads, "h200-additivity-v2-control"
            ),
        )
        loop = PeriodicLoopIR("iteration", owner, 1, 1, (), (actor,), (), (), (), (), ())
        launch = LaunchIR(
            "main", (grid,), (grid,), threads, (1,), residency, "static", (), (loop,)
        )
        kernel = KernelIR("h200-additivity-v2-control", (), (launch,))
        region = LoopRegion(
            "root",
            1,
            PhaseRegion(phase),
            periodic_axis=PeriodicAxisIR(loop_name="iteration", ii_mode="periodic_best"),
        )
        oracle = TileLangWorkloadCostOracle(
            (requirement,), self.profile, self.environment
        )
        result = model_native(
            kernel,
            region,
            self.arch,
            NativeModelOptions(
                resident_ctas_per_sm=residency,
                multi_cta_policy="resource_bound",
                kernel_launch_s=0.0,
                host_dispatch_s=0.0,
            ),
            oracle=oracle,
        )
        if not math.isclose(result.total_s, result.kernel_body_s, rel_tol=0, abs_tol=1e-18):
            raise ValueError("TileSight control contains a non-body timing owner")
        resolutions = oracle.audit_resolutions(estimate_scope="official_wave")
        calibration_ids = sorted(
            {
                item.evidence.calibration_id
                for item in resolutions
                if item.evidence is not None
            }
        )
        expected = self.manifest["source_contract"]["workload_component_id"]
        if calibration_ids != [expected]:
            raise ValueError("coalesced store did not use frozen transfer calibration")
        return {
            "tilesight_scheduled_body_s": float(result.kernel_body_s),
            "per_work_unit_s": float(result.per_work_unit_s),
            "waves": int(result.grid.waves),
            "full_waves": int(result.grid.full_waves),
            "tail_work_units": int(result.grid.tail_work_units),
            "calibration_ids": calibration_ids,
            "timing_owner": "tilesight_scheduled_body",
        }

    def evidence(self) -> dict[str, Any]:
        return {
            "tilesight_source_root": self.source_root.as_posix(),
            "tilesight_revision": self.source_revision,
            "work_cost_profile": self.profile_path.as_posix(),
            "work_cost_profile_sha256": file_sha256(self.profile_path),
            "work_cost_profile_id": self.profile.profile_id,
            "work_cost_profile_digest": self.profile.profile_digest,
            "adapter_source_root": self.adapter_root.as_posix(),
            "adapter_model_source_tree_sha256": self.adapter_source_tree_sha256,
            "module_paths": self.module_paths,
            "work_cost_oracle": self.manifest["source_contract"]["work_cost_oracle"],
            "work_cost_oracle_module": self.manifest["source_contract"][
                "work_cost_oracle_module"
            ],
            "formal_provenance_verified": True,
        }


def _admission_prediction(
    *,
    parameters: Mapping[str, Any],
    models: Mapping[tuple[int, int], Mapping[str, float]],
    sm_count: int,
) -> float:
    key = (
        int(parameters["requested_resident_ctas_per_sm"]),
        int(parameters["threads_per_cta"]),
    )
    coefficients = models[key]
    features = _capacity_features(parameters, sm_count=sm_count)
    return sum(
        coefficients[name] * feature
        for name, feature in zip(
            ("intercept", "equivalent_capacity_waves", "underfilled_amount"),
            features,
            strict=True,
        )
    )


def _bootstrap(
    rows: Sequence[Mapping[str, Any]], *, draws: int, seed: int
) -> dict[str, Any]:
    if draws <= 0 or not rows:
        raise ValueError("bootstrap needs positive draws and rows")
    generator = random.Random(seed)
    point_product: list[list[float]] = [[] for _ in rows]
    point_paired: list[list[float]] = [[] for _ in rows]
    point_product_residual: list[list[float]] = [[] for _ in rows]
    point_paired_residual: list[list[float]] = [[] for _ in rows]
    aggregate_product: list[float] = []
    aggregate_paired: list[float] = []
    payloads = sorted({int(item["parameters"]["payload_bytes_per_cta"]) for item in rows})
    payload_product = {payload: [] for payload in payloads}
    payload_paired = {payload: [] for payload in payloads}
    for _draw in range(draws):
        product_errors = []
        paired_errors = []
        by_payload_product = {payload: [] for payload in payloads}
        by_payload_paired = {payload: [] for payload in payloads}
        for index, row in enumerate(rows):
            tuples = row["raw_observation_tuples"]
            count = len(tuples)
            joint = [tuples[generator.randrange(count)] for _ in range(count)]
            paired_z = statistics.median(item["zero_activity_s"] for item in joint)
            paired_n = statistics.median(item["nonzero_activity_s"] for item in joint)
            nonzero = [
                tuples[generator.randrange(count)]["nonzero_activity_s"]
                for _ in range(count)
            ]
            product_n = statistics.median(nonzero)
            admission = float(row["admission_surface_s"])
            body = float(row["tilesight_scheduled_body_s"])
            paired_residual = paired_n - paired_z - body
            product_residual = product_n - admission - body
            paired_error = (paired_z + body - paired_n) / paired_n
            product_error = (admission + body - product_n) / product_n
            point_paired[index].append(paired_error)
            point_product[index].append(product_error)
            point_paired_residual[index].append(paired_residual)
            point_product_residual[index].append(product_residual)
            paired_errors.append(paired_error)
            product_errors.append(product_error)
            payload = int(row["parameters"]["payload_bytes_per_cta"])
            by_payload_paired[payload].append(paired_error)
            by_payload_product[payload].append(product_error)
        aggregate_paired.append(statistics.median(paired_errors))
        aggregate_product.append(statistics.median(product_errors))
        for payload in payloads:
            payload_paired[payload].append(statistics.median(by_payload_paired[payload]))
            payload_product[payload].append(statistics.median(by_payload_product[payload]))

    interval = lambda values: [_percentile(values, 0.025), _percentile(values, 0.975)]
    return {
        "points": [
            {
                "paired_signed_relative_error_95": interval(point_paired[index]),
                "product_signed_relative_error_95": interval(point_product[index]),
                "paired_interaction_residual_95_s": interval(
                    point_paired_residual[index]
                ),
                "product_prediction_residual_95_s": interval(
                    point_product_residual[index]
                ),
            }
            for index in range(len(rows))
        ],
        "aggregate": {
            "paired_median_signed_relative_error_95": interval(aggregate_paired),
            "product_median_signed_relative_error_95": interval(aggregate_product),
        },
        "payloads": {
            str(payload): {
                "paired_median_signed_relative_error_95": interval(
                    payload_paired[payload]
                ),
                "product_median_signed_relative_error_95": interval(
                    payload_product[payload]
                ),
            }
            for payload in payloads
        },
    }


def _within(interval: Sequence[float], margin: float) -> bool:
    return interval[0] >= -margin and interval[1] <= margin


def _metrics(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    errors = [float(item["absolute_relative_error"]) for item in rows]
    return {
        "count": len(rows),
        "median_absolute_relative_error": statistics.median(errors),
        "p90_absolute_relative_error": _percentile(errors, 0.90),
        "maximum_absolute_relative_error": max(errors),
        "over_25_percent_count": sum(item > 0.25 for item in errors),
        "all_within_25_percent": all(item <= 0.25 for item in errors),
    }


def analyze(
    *,
    manifest: Mapping[str, Any],
    admission: Mapping[str, Any],
    results: Sequence[Mapping[str, Any]],
    body_modeler: Callable[[Mapping[str, Any]], Mapping[str, Any]],
    body_model_evidence: Mapping[str, Any] | None,
    source_evidence: Sequence[Mapping[str, Any]],
    admission_path: Path,
    manifest_path: Path,
    draws: int | None = None,
) -> dict[str, Any]:
    validate_additivity_v2_manifest(manifest)
    models = _admission_models(admission, manifest)
    expected_pairs = _case_pairs(manifest)
    result_pair_ids = [str(item["pair_id"]) for item in results]
    if (
        len(result_pair_ids) != int(manifest["pair_count"])
        or len(set(result_pair_ids)) != len(result_pair_ids)
        or set(result_pair_ids) != set(expected_pairs)
    ):
        raise ValueError("analysis results do not cover the frozen pairs")
    coverage_gate = True
    formal_modeler = type(body_modeler) is TileSightCoalescedStoreModeler
    if formal_modeler:
        actual_body_evidence = body_modeler.evidence()  # type: ignore[union-attr]
        if body_model_evidence is not None and dict(body_model_evidence) != actual_body_evidence:
            raise ValueError("caller-supplied body evidence differs from actual modeler")
    else:
        actual_body_evidence = dict(body_model_evidence or {})
    formal_provenance_gate = formal_modeler and (
        actual_body_evidence.get("formal_provenance_verified") is True
    )
    rows = []
    for result in sorted(results, key=lambda item: item["pair_id"]):
        parameters = result["parameters"]
        admission_s = _admission_prediction(
            parameters=parameters,
            models=models,
            sm_count=int(manifest["target"]["sm_count"]),
        )
        modeled = dict(body_modeler(parameters))
        body_s = float(modeled["tilesight_scheduled_body_s"])
        zero_s = statistics.median(result["zero_measurement"]["durations_s"])
        nonzero_s = statistics.median(result["nonzero_measurement"]["durations_s"])
        product_residual = nonzero_s - admission_s - body_s
        paired_residual = nonzero_s - zero_s - body_s
        product_error = (admission_s + body_s - nonzero_s) / nonzero_s
        paired_error = (zero_s + body_s - nonzero_s) / nonzero_s
        rows.append(
            {
                "pair_id": result["pair_id"],
                "parameters": parameters,
                "position_role": expected_pairs[result["pair_id"]]["nonzero"][
                    "position_role"
                ],
                "gpu_uuid": result["gpu_uuid"],
                "run_identity_digest": result["run_identity_digest"],
                "result_digest": result["result_digest"],
                "raw_observation_tuples": result["raw_observation_tuples"],
                "cupti_zero_median_s": zero_s,
                "cupti_nonzero_median_s": nonzero_s,
                "admission_surface_s": admission_s,
                **modeled,
                "predicted_cupti_activity_s": admission_s + body_s,
                "admission_disabled_prediction_s": body_s,
                "paired_interaction_residual_s": paired_residual,
                "product_prediction_residual_s": product_residual,
                "paired_signed_relative_error": paired_error,
                "product_signed_relative_error": product_error,
                "absolute_relative_error": abs(product_error),
                "within_25_percent": abs(product_error) <= 0.25,
            }
        )

    bootstrap_draws = (
        int(manifest["statistical_contract"]["bootstrap_repetitions"])
        if draws is None
        else draws
    )
    bootstrap_contract_gate = bootstrap_draws == int(
        manifest["statistical_contract"]["bootstrap_repetitions"]
    )
    seed = int(str(manifest["inventory_digest"])[:16], 16)
    bootstrap = _bootstrap(rows, draws=bootstrap_draws, seed=seed)
    for row, intervals in zip(rows, bootstrap["points"], strict=True):
        row.update(intervals)

    by_domain = {}
    for domain in manifest["design"]["observed_residency_thread_pairs"]:
        key = (int(domain["resident_ctas_per_sm"]), int(domain["threads_per_cta"]))
        selected = [
            row
            for row in rows
            if (
                int(row["parameters"]["requested_resident_ctas_per_sm"]),
                int(row["parameters"]["threads_per_cta"]),
            )
            == key
        ]
        by_domain[f"r{key[0]}.t{key[1]}"] = _metrics(selected)
    by_payload = {
        str(payload): _metrics(
            [
                row
                for row in rows
                if int(row["parameters"]["payload_bytes_per_cta"]) == payload
            ]
        )
        for payload in manifest["design"]["payload_bytes_per_cta"]
    }
    overall = _metrics(rows)
    margin = float(manifest["gate_contract"]["practical_equivalence_margin"])
    aggregate_ci = bootstrap["aggregate"]
    payload_ci = bootstrap["payloads"]
    bias_gate = all(
        _within(interval, margin)
        for interval in (
            aggregate_ci["paired_median_signed_relative_error_95"],
            aggregate_ci["product_median_signed_relative_error_95"],
            *(
                item[name]
                for item in payload_ci.values()
                for name in (
                    "paired_median_signed_relative_error_95",
                    "product_median_signed_relative_error_95",
                )
            ),
        )
    )
    all_points = overall["all_within_25_percent"]
    domain_gate = all(item["all_within_25_percent"] for item in by_domain.values())
    payload_gate = all(item["all_within_25_percent"] for item in by_payload.values())
    owner_gate = all(
        math.isclose(
            row["admission_disabled_prediction_s"],
            row["tilesight_scheduled_body_s"],
            rel_tol=0,
            abs_tol=0,
        )
        and row["calibration_ids"]
        == [manifest["source_contract"]["workload_component_id"]]
        for row in rows
    )
    numerical_passed = (
        all_points and domain_gate and payload_gate and bias_gate and owner_gate
    )
    passed = (
        coverage_gate
        and bootstrap_contract_gate
        and formal_provenance_gate
        and numerical_passed
    )
    artifact = {
        "schema_version": "h200-admission-additivity-analysis/v2",
        "contract": {
            "inventory_digest": manifest["inventory_digest"],
            "p3_cupti_values_used_to_fit_admission_or_body": False,
            "body_owner": "TileSight model_native via frozen Work calibration",
            "admission_owner": manifest["source_contract"]["admission_model_revision"],
            "kernel_launch_s": 0.0,
            "host_dispatch_s": 0.0,
            "small_tile_adjustment": "neutral",
            "bootstrap_repetitions": bootstrap_draws,
            "bootstrap_seed": seed,
            "bootstrap_seed_derivation": manifest["statistical_contract"][
                "bootstrap_seed_derivation"
            ],
            "relative_error_threshold": 0.25,
            "practical_equivalence_margin": margin,
        },
        "metrics": {
            "overall": overall,
            "by_domain": by_domain,
            "by_payload_bytes_per_cta": by_payload,
            "bootstrap": {
                "aggregate": aggregate_ci,
                "payloads": payload_ci,
            },
        },
        "gate": {
            "all_204_pairs_comparable_and_modeled": coverage_gate,
            "frozen_10000_bootstrap_repetitions_used": bootstrap_contract_gate,
            "formal_backend_provenance_verified": formal_provenance_gate,
            "all_points_within_25_percent": all_points,
            "all_domains_within_25_percent": domain_gate,
            "all_payloads_within_25_percent": payload_gate,
            "all_bias_intervals_within_12_5_percent": bias_gate,
            "timing_owners_mutually_exclusive": owner_gate,
            "all_numerical_checks_passed": numerical_passed,
            "all_acceptance_checks_passed": passed,
            "next_action": (
                "integrate_device_execution_residual_binding"
                if passed
                else "classify_residuals_without_hotfix"
            ),
        },
        "cost_owner_matrix": {
            "tilesight_scheduled_body": "TileSight model_native only",
            "device_admission": "h200-admission-capacity-wave/v2 only",
            "small_tile": "neutral",
            "kernel_launch": 0.0,
            "host_dispatch": 0.0,
        },
        "evidence": {
            "manifest": {
                "path": manifest_path.as_posix(),
                "sha256": file_sha256(manifest_path),
                "inventory_digest": manifest["inventory_digest"],
            },
            "admission_analysis": {
                "path": admission_path.as_posix(),
                "sha256": file_sha256(admission_path),
                "analysis_digest": admission["analysis_digest"],
            },
            "body_model": actual_body_evidence,
            "analyzer": {
                "path": Path(__file__).resolve().as_posix(),
                "sha256": file_sha256(Path(__file__)),
            },
            "result_indexes": list(source_evidence),
        },
        "pairs": rows,
    }
    artifact["analysis_digest"] = stable_json_digest(artifact)
    return artifact


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--admission-analysis", type=Path, required=True)
    parser.add_argument("--split-manifest", type=Path, required=True)
    parser.add_argument("--result-index", type=Path, action="append", required=True)
    parser.add_argument("--cuda-source", type=Path, required=True)
    parser.add_argument("--runner", type=Path, required=True)
    parser.add_argument("--tilesight-source-root", type=Path, required=True)
    parser.add_argument("--adapter-source-root", type=Path, required=True)
    parser.add_argument("--work-cost-profile", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()

    manifest = _read(arguments.split_manifest)
    validate_additivity_v2_manifest(manifest)
    _validate_frozen_programs(
        manifest=manifest,
        cuda_source=arguments.cuda_source,
        runner=arguments.runner,
        analyzer=Path(__file__),
    )
    source = manifest["source_contract"]
    profile_path = arguments.work_cost_profile or Path(source["work_cost_profile_path"])
    _validate_profile(profile_path, source)
    admission = _read(arguments.admission_analysis)
    results, sources = _load_results(
        manifest_path=arguments.split_manifest,
        manifest=manifest,
        index_paths=arguments.result_index,
        cuda_source=arguments.cuda_source,
        runner=arguments.runner,
    )
    modeler = TileSightCoalescedStoreModeler(
        tilesight_source_root=arguments.tilesight_source_root,
        adapter_source_root=arguments.adapter_source_root,
        profile_path=profile_path,
        manifest=manifest,
    )
    artifact = analyze(
        manifest=manifest,
        admission=admission,
        results=results,
        body_modeler=modeler,
        body_model_evidence=None,
        source_evidence=sources,
        admission_path=arguments.admission_analysis,
        manifest_path=arguments.split_manifest,
    )
    _write(arguments.output, artifact)
    print(json.dumps({"metrics": artifact["metrics"], "gate": artifact["gate"]}, indent=2))
    return 0 if artifact["gate"]["all_acceptance_checks_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
