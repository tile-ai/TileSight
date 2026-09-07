"""Audit frozen transfer P3 measurements against the formal v4 cost route."""

from __future__ import annotations

import argparse
import inspect
import json
import math
import random
import statistics
import subprocess
import sys
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

if __package__:
    from tools.analyze_h200_admission_v2 import _capacity_features
    from tools.analyze_h200_transfer_calibration import (
        _validate_digest,
        summarize_raw_pairs,
    )
    from tools.h200_transfer_calibration_inventory import (
        build_transfer_inventories,
    )
    from tools.run_h200_transfer_calibration import _validate_resumed_result
    from tools.tileops_cupti_validation import file_sha256, stable_json_digest
else:
    from analyze_h200_admission_v2 import _capacity_features
    from analyze_h200_transfer_calibration import (
        _validate_digest,
        summarize_raw_pairs,
    )
    from h200_transfer_calibration_inventory import build_transfer_inventories
    from run_h200_transfer_calibration import _validate_resumed_result
    from tileops_cupti_validation import file_sha256, stable_json_digest

from tilesight_for_tilelang.lowering.direct_access_cost import (
    DirectAccessPhaseBinding,
    H200DirectAccessCostProvider,
    direct_store_v4_domain_issues,
    load_direct_store_v4_pack,
)
from tilesight_for_tilelang.lowering.transfer_contracts import ExactAccessStreamFact

_DIGEST = "a" * 64
_TILESIGHT_REVISION = "c8be8db3e0230cb739effeae01fc65a5fd981561"


def _read(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError(f"JSON root must be an object: {path}")
    return value


def _stream(stimulus: Mapping[str, Any]) -> ExactAccessStreamFact:
    return ExactAccessStreamFact(
        direction="write",
        total_logical_bytes=int(stimulus["total_logical_bytes_per_cta"]),
        participating_threads=int(stimulus["participating_threads"]),
        semantic_access_bytes=int(stimulus["semantic_access_bytes"]),
        total_access_count=int(stimulus["total_access_count"]),
        max_accesses_per_thread=int(stimulus["max_accesses_per_thread"]),
        coalescing_policy="ideal_contiguous",
        source_access_ids=("p3:store",),
    )


def _provider(
    stimulus: Mapping[str, Any], pack: Mapping[str, Any]
) -> H200DirectAccessCostProvider:
    logical_bytes = int(stimulus["total_logical_bytes_per_cta"])
    return H200DirectAccessCostProvider(
        pack=pack,
        bindings=(
            DirectAccessPhaseBinding(
                phase_id="phase:store",
                stream=_stream(stimulus),
                physical_bytes_per_cta=math.ceil(logical_bytes / 128) * 128,
                memory_demand_digest=_DIGEST,
                memory_hierarchy_evidence_digests=("b" * 64,),
                shared_memory_evidence_digests=(),
                memory_capacity_digest="c" * 64,
            ),
        ),
        total_work_units=int(stimulus["grid_ctas"]),
        block_threads=int(stimulus["block_threads"]),
        configured_residency=int(stimulus["requested_resident_ctas_per_sm"]),
    )


class _FormalTileSightModeler:
    """Call official TileSight model_native through the production cost oracle."""

    def __init__(self, *, source_root: Path, pack: Mapping[str, Any]) -> None:
        source_root = source_root.resolve()
        revision = subprocess.run(
            ["git", "-C", str(source_root), "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        status = subprocess.run(
            ["git", "-C", str(source_root), "status", "--porcelain"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        if revision != _TILESIGHT_REVISION or status:
            raise ValueError("TileSight source is not the frozen clean revision")
        sys.path.insert(0, str(source_root))
        import tilesight

        from tilesight_for_tilelang.architecture import make_tilesight_arch
        from tilesight_for_tilelang.lowering.costs import (
            WorkCostEnvironment,
            default_work_cost_profile_path,
            load_work_cost_profile,
        )

        module_path = Path(inspect.getfile(tilesight)).resolve()
        try:
            module_path.relative_to(source_root)
        except ValueError as error:
            raise ValueError("imported TileSight is outside the frozen source") from error
        self.pack = pack
        self.profile = load_work_cost_profile(default_work_cost_profile_path())
        self.environment = WorkCostEnvironment(
            target_arch="sm_90a",
            gpu_name="NVIDIA H200",
            sm_clock_mhz=1500,
            clock_lock_state="locked",
            physical_sm_count=132,
            tilelang_version="0.1.12",
        )
        self.arch = make_tilesight_arch("h200", "microbench")
        self.source_root = source_root
        self.revision = revision
        self.module_path = module_path

    def __call__(self, stimulus: Mapping[str, Any]) -> dict[str, Any]:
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

        provider = _provider(stimulus, self.pack)
        threads = int(stimulus["block_threads"])
        grid = int(stimulus["grid_ctas"])
        residency = int(stimulus["requested_resident_ctas_per_sm"])
        logical_elements = int(stimulus["total_access_count"])
        signature = (("assignment", "store", "float32", 1),)
        key = {
            "tl.work.kind": "pointwise",
            "tl.work.has_sfu": False,
            "tl.work.flops": 0,
            "tl.work.bytes": 0,
            "tl.work.dtype": "float32",
            "tl.work.expression_signature": signature,
            "tl.work.logical_elements": logical_elements,
            "tl.topology.semantic_threads": threads,
            "tl.topology.pipeline_stages": 1,
            "tl.topology.dependency_pattern": "acyclic",
        }
        model = next(
            item
            for item in self.profile.models
            if item.calibration_id == "pointwise.cuda.operation-mix.v1"
        )
        contract = self.profile.context_contract(model.context_contract_id)
        requirement = CalibrationRequirement(
            phase_id="phase:store",
            component_id=model.component_id,
            calibration_key_fields=key,
            logical_resources=model.logical_resources,
            context_fields=(*contract.variable_fields, *contract.invariant_fields),
        )
        work = Work(
            "pointwise",
            flops=0,
            bytes=0,
            attrs=tuple(
                (name, value)
                for name, value in key.items()
                if name.startswith("tl.work.")
                and name not in {"tl.work.kind", "tl.work.flops", "tl.work.bytes"}
            ),
        )
        owner = "p3-direct-store-loop"
        phase = Phase("phase:store", "cta", owner, work)
        actor = ActorIR(
            "cta",
            None,
            (phase,),
            execution_scope="cta",
            execution_domain=ExecutionDomain("cta", 1, threads, "p3-direct-store"),
        )
        loop = PeriodicLoopIR(
            "iteration", owner, 1, 1, (), (actor,), (), (), (), (), ()
        )
        launch = LaunchIR(
            "main", (grid,), (grid,), threads, (1,), residency, "static", (), (loop,)
        )
        kernel = KernelIR("p3-direct-store", (), (launch,))
        region = LoopRegion(
            "root",
            1,
            PhaseRegion(phase),
            periodic_axis=PeriodicAxisIR(
                loop_name="iteration", ii_mode="periodic_best"
            ),
        )
        oracle = TileLangWorkloadCostOracle(
            (requirement,),
            self.profile,
            self.environment,
            direct_access_cost_provider=provider,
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
        if not math.isclose(
            result.total_s, result.kernel_body_s, rel_tol=0.0, abs_tol=1e-18
        ):
            raise ValueError("formal P3 TileSight call contains non-body time")
        evidence = tuple(
            item.evidence
            for item in oracle.audit_resolutions(estimate_scope="official_wave")
            if item.evidence is not None
        )
        if not evidence or any(
            item.calibration_id != "tilelang.phase-cost.compose.max.v2"
            for item in evidence
        ):
            raise ValueError("formal P3 call did not consume direct-store v4")
        return {
            "body_s": float(result.kernel_body_s),
            "waves": int(result.grid.waves),
            "full_waves": int(result.grid.full_waves),
            "tail_work_units": int(result.grid.tail_work_units),
            "phase_cost_evidence_count": len(evidence),
        }

    def evidence(self) -> dict[str, Any]:
        return {
            "tilesight_source_root": self.source_root.as_posix(),
            "tilesight_revision": self.revision,
            "tilesight_module": self.module_path.as_posix(),
            "work_profile_id": self.profile.profile_id,
            "work_profile_digest": self.profile.profile_digest,
            "formal_entry": "TileLangWorkloadCostOracle -> TileSight model_native",
        }


def _admission_models(
    admission: Mapping[str, Any], target: Mapping[str, Any]
) -> dict[tuple[int, int], Mapping[str, float]]:
    _validate_digest(admission, "analysis_digest", "admission analysis")
    if admission.get("model_revision") != "h200-admission-capacity-wave/v2":
        raise ValueError("P3 requires the confirmed admission v2 model")
    if admission.get("target") != target:
        raise ValueError("admission target differs from transfer P3")
    if admission.get("gate", {}).get("all_acceptance_checks_passed") is not True:
        raise ValueError("admission model did not pass its independent gate")
    result = {}
    for item in admission["domains"]:
        domain = item["domain"]
        result[
            (
                int(domain["resident_ctas_per_sm"]),
                int(domain["threads_per_cta"]),
            )
        ] = item["coefficients_s"]
    return result


def _admission_s(
    stimulus: Mapping[str, Any],
    models: Mapping[tuple[int, int], Mapping[str, float]],
) -> float:
    key = (
        int(stimulus["requested_resident_ctas_per_sm"]),
        int(stimulus["block_threads"]),
    )
    coefficients = models[key]
    features = _capacity_features(
        {
            "active_ctas": int(stimulus["grid_ctas"]),
            "requested_resident_ctas_per_sm": key[0],
            "threads_per_cta": key[1],
        },
        sm_count=132,
    )
    return sum(
        float(coefficients[name]) * feature
        for name, feature in zip(
            ("intercept", "equivalent_capacity_waves", "underfilled_amount"),
            features,
            strict=True,
        )
    )


def _load_partitioned_results(
    *,
    manifest: Mapping[str, Any],
    pack_path: Path,
    index_paths: Sequence[Path],
) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]]]:
    expected = {case["case_id"]: case for case in manifest["cases"]}
    results: dict[str, dict[str, Any]] = {}
    sources = []
    for index_path in index_paths:
        index = _read(index_path)
        run = _read(index_path.parent / "run-identity.json")
        compilation = _read(index_path.parent / "compilation.json")
        _validate_digest(index, "index_digest", "P3 results index")
        _validate_digest(run, "run_identity_digest", "P3 run identity")
        _validate_digest(compilation, "compilation_digest", "P3 compilation")
        if (
            index.get("dataset_role") != "p3_replacement"
            or index.get("fit_allowed") is not False
            or run.get("dataset_role") != "p3_replacement"
        ):
            raise ValueError("P3 result role drifted")
        if index.get("inventory_digest") != manifest["inventory_digest"] or run.get(
            "inventory_digest"
        ) != manifest["inventory_digest"]:
            raise ValueError("P3 inventory identity drifted")
        if index.get("model_pack_sha256") != file_sha256(pack_path) or run.get(
            "model_pack_sha256"
        ) != file_sha256(pack_path):
            raise ValueError("P3 run is not bound to the promoted v4 pack")
        if index.get("run_identity_digest") != run["run_identity_digest"]:
            raise ValueError("P3 index/run identity mismatch")
        if run.get("compilation_digest") != compilation["compilation_digest"]:
            raise ValueError("P3 run/compilation identity mismatch")
        binary = index_path.parent / "h200-transfer-calibration-control"
        sass = index_path.parent / "h200-transfer-calibration-control.sass"
        if compilation.get("binary_sha256") != file_sha256(binary):
            raise ValueError("P3 binary evidence drifted")
        if compilation.get("sass_sha256") != file_sha256(sass):
            raise ValueError("P3 SASS evidence drifted")
        indexed = {item["case_id"]: item["result_digest"] for item in index["results"]}
        if indexed.keys() != set(run["case_ids"]):
            raise ValueError("P3 partition case inventory drifted")
        for case_id in run["case_ids"]:
            if case_id not in expected or case_id in results:
                raise ValueError("P3 partitions overlap or contain an unknown case")
            case = expected[case_id]
            case_dir = index_path.parent / case_id.replace(".", "-")
            result = _read(case_dir / "result.json")
            _validate_resumed_result(
                result,
                case=case,
                case_dir=case_dir,
                run_digest=run["run_identity_digest"],
            )
            if indexed[case_id] != result["result_digest"]:
                raise ValueError("P3 indexed result digest drifted")
            results[case_id] = result
        sources.append(
            {
                "index_path": index_path.as_posix(),
                "index_sha256": file_sha256(index_path),
                "index_digest": index["index_digest"],
                "run_identity_digest": run["run_identity_digest"],
                "compilation_digest": compilation["compilation_digest"],
                "gpu_uuid": run["gpu_uuid"],
                "partition_count": run["partition_count"],
                "partition_index": run["partition_index"],
            }
        )
    if set(results) != set(expected):
        missing = sorted(set(expected) - set(results))
        raise ValueError(f"P3 partition union is incomplete: {missing[:5]}")
    return results, sources


def _metrics(rows: Sequence[Mapping[str, Any]], field: str) -> dict[str, Any]:
    values = [abs(float(row[field])) for row in rows]
    return {
        "case_count": len(values),
        "median_absolute_relative_error": statistics.median(values),
        "mean_absolute_relative_error": statistics.fmean(values),
        "maximum_absolute_relative_error": max(values),
        "over_25_percent_count": sum(value > 0.25 for value in values),
        "all_within_25_percent": all(value <= 0.25 for value in values),
    }


def _percentile(values: Sequence[float], probability: float) -> float:
    ordered = sorted(values)
    coordinate = (len(ordered) - 1) * probability
    left = math.floor(coordinate)
    fraction = coordinate - left
    right = min(left + 1, len(ordered) - 1)
    return ordered[left] + fraction * (ordered[right] - ordered[left])


def _bootstrap_bias(
    rows: Sequence[Mapping[str, Any]], *, draws: int, seed: int
) -> dict[str, Any]:
    generator = random.Random(seed)
    payloads = sorted(
        {int(row["stimulus"]["total_logical_bytes_per_cta"]) for row in rows}
    )
    aggregate_paired = []
    aggregate_product = []
    by_payload_paired = {payload: [] for payload in payloads}
    by_payload_product = {payload: [] for payload in payloads}
    for _draw in range(draws):
        paired_errors = []
        product_errors = []
        payload_paired = {payload: [] for payload in payloads}
        payload_product = {payload: [] for payload in payloads}
        for row in rows:
            raw = row["raw_observation_tuples"]
            count = len(raw)
            joint = [raw[generator.randrange(count)] for _ in range(count)]
            zero_s = statistics.median(item["zero_activity_s"] for item in joint)
            store_s = statistics.median(item["store_activity_s"] for item in joint)
            product_store_s = statistics.median(
                raw[generator.randrange(count)]["store_activity_s"]
                for _ in range(count)
            )
            body_s = float(row["formal_tilesight_body_s"])
            admission_s = float(row["admission_v2_s"])
            paired_error = (zero_s + body_s - store_s) / store_s
            product_error = (admission_s + body_s - product_store_s) / product_store_s
            paired_errors.append(paired_error)
            product_errors.append(product_error)
            payload = int(row["stimulus"]["total_logical_bytes_per_cta"])
            payload_paired[payload].append(paired_error)
            payload_product[payload].append(product_error)
        aggregate_paired.append(statistics.median(paired_errors))
        aggregate_product.append(statistics.median(product_errors))
        for payload in payloads:
            by_payload_paired[payload].append(statistics.median(payload_paired[payload]))
            by_payload_product[payload].append(
                statistics.median(payload_product[payload])
            )

    def interval(values: Sequence[float]) -> list[float]:
        return [_percentile(values, 0.025), _percentile(values, 0.975)]

    return {
        "draws": draws,
        "seed": seed,
        "aggregate": {
            "paired_median_signed_relative_error_95": interval(aggregate_paired),
            "product_median_signed_relative_error_95": interval(aggregate_product),
        },
        "by_payload_bytes_per_cta": {
            str(payload): {
                "paired_median_signed_relative_error_95": interval(
                    by_payload_paired[payload]
                ),
                "product_median_signed_relative_error_95": interval(
                    by_payload_product[payload]
                ),
            }
            for payload in payloads
        },
    }


def analyze(
    *,
    manifest: Mapping[str, Any],
    pack_path: Path,
    admission: Mapping[str, Any],
    index_paths: Sequence[Path],
    tilesight_source_root: Path,
) -> dict[str, Any]:
    if manifest != build_transfer_inventories()["p3_replacement"]:
        raise ValueError("P3 manifest differs from the frozen inventory builder")
    pack = load_direct_store_v4_pack(pack_path)
    results, sources = _load_partitioned_results(
        manifest=manifest,
        pack_path=pack_path,
        index_paths=index_paths,
    )
    admission_models = _admission_models(admission, manifest["target"])
    modeler = _FormalTileSightModeler(
        source_root=tilesight_source_root,
        pack=pack,
    )
    rows = []
    reason_counts: Counter[str] = Counter()
    observation_ids: set[str] = set()
    for case in manifest["cases"]:
        result = results[case["case_id"]]
        raw = result["raw_observation_tuples"]
        for item in raw:
            identity = item["observation_identity_digest"]
            if identity in observation_ids:
                raise ValueError("P3 observation identity is duplicated")
            observation_ids.add(identity)
        summary = summarize_raw_pairs(raw)
        observed_body = float(summary["paired_delta_median_s"])
        observed_kernel = float(result["store_measurement"]["median_s"])
        observed_zero = float(result["zero_measurement"]["median_s"])
        stimulus = case["stimulus"]
        stream = _stream(stimulus)
        issues = direct_store_v4_domain_issues(
            pack=pack,
            stream=stream,
            block_threads=int(stimulus["block_threads"]),
            configured_residency=int(
                stimulus["requested_resident_ctas_per_sm"]
            ),
        )
        reason_counts.update(issues)
        row = {
            "case_id": case["case_id"],
            "purpose": case["purpose"],
            "stimulus": stimulus,
            "formal_status": (
                "complete" if not issues else "outside_calibration_validity"
            ),
            "calibration_domain_issues": issues,
            "cupti_zero_median_s": observed_zero,
            "cupti_store_median_s": observed_kernel,
            "cupti_paired_body_median_s": observed_body,
            "raw_observation_tuples": raw,
            "result_digest": result["result_digest"],
        }
        if not issues:
            modeled = modeler(stimulus)
            body = float(modeled["body_s"])
            admission_s = _admission_s(stimulus, admission_models)
            paired_error = (body - observed_body) / observed_body
            product_error = (admission_s + body - observed_kernel) / observed_kernel
            row.update(
                {
                    "formal_tilesight_body_s": body,
                    "formal_tilesight_grid": {
                        key: modeled[key]
                        for key in (
                            "waves",
                            "full_waves",
                            "tail_work_units",
                            "phase_cost_evidence_count",
                        )
                    },
                    "admission_v2_s": admission_s,
                    "predicted_cupti_kernel_s": admission_s + body,
                    "paired_signed_relative_error": paired_error,
                    "product_signed_relative_error": product_error,
                    "within_25_percent": abs(product_error) <= 0.25,
                    "formal_cost_route": (
                        "semantic access stream -> cache physical bytes -> "
                        "TileLangWorkloadCostOracle -> TileSight official waves"
                    ),
                    "supporting_calibration_ids": (
                        "h200.direct-store.local-completion.v4",
                        "h200.direct-store.resource-service.v4",
                        "h200-admission-capacity-wave/v2",
                    ),
                }
            )
        rows.append(row)
    expected_observations = int(manifest["case_count"]) * 20
    if len(observation_ids) != expected_observations:
        raise ValueError("P3 observation union is incomplete")
    supported = [row for row in rows if row["formal_status"] == "complete"]
    unsupported = [row for row in rows if row["formal_status"] != "complete"]
    paired_metrics = _metrics(supported, "paired_signed_relative_error")
    product_metrics = _metrics(supported, "product_signed_relative_error")
    by_domain = {}
    for residency, threads in sorted(
        {
            (
                int(row["stimulus"]["requested_resident_ctas_per_sm"]),
                int(row["stimulus"]["block_threads"]),
            )
            for row in supported
        }
    ):
        selected = [
            row
            for row in supported
            if (
                int(row["stimulus"]["requested_resident_ctas_per_sm"]),
                int(row["stimulus"]["block_threads"]),
            )
            == (residency, threads)
        ]
        by_domain[f"r{residency}.t{threads}"] = _metrics(
            selected, "product_signed_relative_error"
        )
    by_payload = {
        str(payload): _metrics(
            [
                row
                for row in supported
                if int(row["stimulus"]["total_logical_bytes_per_cta"]) == payload
            ],
            "product_signed_relative_error",
        )
        for payload in sorted(
            {
                int(row["stimulus"]["total_logical_bytes_per_cta"])
                for row in supported
            }
        )
    }
    bootstrap = _bootstrap_bias(
        supported,
        draws=10_000,
        seed=int(str(manifest["inventory_digest"])[:16], 16),
    )
    bias_intervals = (
        *bootstrap["aggregate"].values(),
        *(
            interval
            for payload in bootstrap["by_payload_bytes_per_cta"].values()
            for interval in payload.values()
        ),
    )
    bias_passed = all(
        interval[0] >= -0.125 and interval[1] <= 0.125
        for interval in bias_intervals
    )
    supported_accuracy_passed = (
        paired_metrics["all_within_25_percent"]
        and product_metrics["all_within_25_percent"]
        and all(item["all_within_25_percent"] for item in by_domain.values())
        and all(item["all_within_25_percent"] for item in by_payload.values())
        and bias_passed
    )
    full_coverage = not unsupported
    status = (
        "pass_product_release"
        if full_coverage and supported_accuracy_passed
        else "partial_calibration_coverage"
        if not full_coverage
        else "fail_accuracy"
    )
    report = {
        "schema_version": "h200-transfer-formal-p3-report/v4",
        "status": status,
        "p3_used_for_fitting": False,
        "inventory_digest": manifest["inventory_digest"],
        "model_pack_digest": pack["pack_digest"],
        "model_pack_sha256": file_sha256(pack_path),
        "admission_analysis_digest": admission["analysis_digest"],
        "case_count": len(rows),
        "observation_count": len(observation_ids),
        "formal_supported_case_count": len(supported),
        "outside_calibration_validity_case_count": len(unsupported),
        "outside_calibration_validity_reasons": dict(sorted(reason_counts.items())),
        "metrics": {
            "supported_paired_body": paired_metrics,
            "supported_product_kernel": product_metrics,
            "supported_product_by_physical_domain": by_domain,
            "supported_product_by_payload_bytes_per_cta": by_payload,
            "signed_error_bootstrap": bootstrap,
        },
        "gate": {
            "all_204_cases_measured": len(rows) == 204,
            "all_204_cases_formally_supported": full_coverage,
            "supported_cases_within_25_percent": supported_accuracy_passed,
            "supported_bias_intervals_within_12_5_percent": bias_passed,
            "product_release_allowed": full_coverage and supported_accuracy_passed,
            "next_action": (
                "extend_calibration_domain_without_using_p3_for_fit"
                if unsupported
                else "classify_accuracy_residuals_without_hotfix"
            ),
        },
        "measurement_sources": sources,
        "formal_model_source": modeler.evidence(),
        "analyzer_source_sha256": file_sha256(Path(__file__)),
        "rows": rows,
    }
    report["report_digest"] = stable_json_digest(report)
    return report


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--model-pack", type=Path, required=True)
    parser.add_argument("--admission-analysis", type=Path, required=True)
    parser.add_argument("--tilesight-source-root", type=Path, required=True)
    parser.add_argument(
        "--results-index", type=Path, action="append", required=True
    )
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    report = analyze(
        manifest=_read(arguments.manifest),
        pack_path=arguments.model_pack,
        admission=_read(arguments.admission_analysis),
        index_paths=arguments.results_index,
        tilesight_source_root=arguments.tilesight_source_root,
    )
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    arguments.output.write_text(
        json.dumps(report, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return 0 if report["status"] == "pass_product_release" else 1


if __name__ == "__main__":
    raise SystemExit(main())
