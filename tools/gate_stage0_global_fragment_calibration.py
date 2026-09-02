"""Fail-closed Stage-0 acceptance gate for global-to-fragment calibration."""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from tilesight_for_tilelang.contracts import byte_digest, content_digest
from tilesight_for_tilelang.lowering import load_work_cost_profile

CALIBRATION_ID = "transfer.copy.global-fragment.v1"
SOURCE_ID = "global-fragment-stream-64x128-20260901"


def _load(path: Path) -> dict:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError(f"{path}: JSON root must be an object")
    return value


def _json_files(root: Path) -> dict[str, str]:
    return {
        str(path.relative_to(root)).replace("\\", "/"): content_digest(_load(path))
        for path in sorted(root.rglob("*.json"))
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    arguments = parser.parse_args()
    root = arguments.repo_root.resolve()
    pack = root / "calibration_packs" / "h200-sm90a-1500mhz-work-v1"
    manifest_path = pack / "manifest.json"
    summary_path = (
        root / "docs" / "manifests" / "tileops-global-fragment-calibration-summary.json"
    )
    cuda_path = (
        root
        / "artifacts"
        / "h200-work-calibration-20260901"
        / "global_fragment_stream-64x128.chain128.cu"
    )
    evidence_root = root / "artifacts" / "h200-work-calibration-20260901"
    cupti_summary_path = evidence_root / "global_fragment_stream-64x128.cupti-activity-summary.json"
    gpu_before_path = evidence_root / "global_fragment_stream-64x128.gpu-state-before.csv"
    gpu_after_path = evidence_root / "global_fragment_stream-64x128.gpu-state-after.csv"
    errors: list[str] = []

    try:
        profile = load_work_cost_profile(manifest_path)
        models = [item for item in profile.models if item.calibration_id == CALIBRATION_ID]
        if len(models) != 1:
            errors.append(f"expected one {CALIBRATION_ID} model, found {len(models)}")
        else:
            selectors = dict(models[0].selector_fields)
            expected = {
                "tl.work.engine": "copy",
                "tl.work.source_scope": "global",
                "tl.work.target_scope": "fragment",
            }
            if any(selectors.get(key) != value for key, value in expected.items()):
                errors.append("global-fragment selector identity drifted")
        source = profile.source(SOURCE_ID)
        payload_path = pack / source.path
        payload = _load(payload_path)
        if content_digest(payload) != source.payload_digest:
            errors.append("global-fragment payload digest does not match the manifest")
        if payload.get("timing_source") != "CUPTI activity":
            errors.append("calibration timing authority is not CUPTI activity")
        provenance = payload.get("provenance", {})
        if provenance.get("sm_clock_mhz") != 1500 or provenance.get(
            "memory_clock_mhz"
        ) != 3201:
            errors.append("locked H200 clock identity drifted")
        key = payload.get("key", {})
        if key.get("stream_addresses_reused_within_launch") is not False or key.get(
            "disjoint_slab_per_launch"
        ) is not True:
            errors.append("calibration no-address-reuse contract is missing")
        evidence_sha256 = provenance.get("evidence_sha256", {})
        bound_files = {
            "generated_cuda_chain128": cuda_path,
            "cupti_activity_summary": cupti_summary_path,
            "gpu_state_before": gpu_before_path,
            "gpu_state_after": gpu_after_path,
        }
        for field, path in bound_files.items():
            observed = byte_digest(path.read_bytes())
            if evidence_sha256.get(field) != observed:
                errors.append(f"{field} does not bind the checked-in evidence")
        cupti_summary = _load(cupti_summary_path)
        if cupti_summary.get("schema_version") != "tilesight-cupti-activity-summary/v1":
            errors.append("raw CUPTI activity summary schema drifted")
        expected_points = [
            {
                key: point[key]
                for key in ("average_us", "chain_iterations", "median_us", "stddev_us")
            }
            for point in payload.get("points", ())
        ]
        if cupti_summary.get("points") != expected_points:
            errors.append("profile points disagree with retained CUPTI activity summary")
        if float(payload.get("r_squared", 0.0)) <= 0.999:
            errors.append("calibration linear fit is below the frozen threshold")
        reconstructed = (
            key["request_bytes_per_iteration_per_cta"]
            * key["sm_count"]
            / payload["transfer_latency_s_per_iteration"]
        )
        if abs(reconstructed / payload["effective_device_bandwidth_bytes_per_s"] - 1.0) > 1e-12:
            errors.append("effective bandwidth cannot be reconstructed from CUPTI slope")

        summary = _load(summary_path)
        summary_calibration = summary.get("calibration", {})
        if summary_calibration.get("calibration_id") != CALIBRATION_ID:
            errors.append("Stage-0 calibration summary references another model")
        if summary_calibration.get("timing_source") != payload.get("timing_source"):
            errors.append("summary timing source disagrees with source payload")
        if (
            summary_calibration.get("device_bandwidth_bytes_per_s")
            != payload.get("effective_device_bandwidth_bytes_per_s")
        ):
            errors.append("summary bandwidth disagrees with source payload")
        for field in (
            "cupti_activity_summary_sha256",
            "generated_cuda_chain128_sha256",
        ):
            evidence_key = field.removesuffix("_sha256")
            if summary_calibration.get(field) != evidence_sha256.get(evidence_key):
                errors.append(f"Stage-0 summary does not retain {field}")

        cuda = cuda_path.read_text(encoding="utf-8", errors="replace").lower()
        if "tma" in cuda or "cp.async.bulk.tensor" in cuda:
            errors.append("audited ordinary LD/ST artifact unexpectedly contains TMA")
        if "float4" not in cuda:
            errors.append("audited artifact no longer contains vectorized float4 loads")
        if "blockidx.x) * 1048576" not in cuda or "stream_index * 8192" not in cuda:
            errors.append("audited artifact no longer proves disjoint CTA/iteration slabs")
        if evidence_sha256.get("generated_cuda_chain128") != payload.get(
            "points", [{}]
        )[-1].get("generated_cuda_sha256"):
            errors.append("chain-128 CUDA identity disagrees with its measured point")

        before = _json_files(pack)
        with tempfile.TemporaryDirectory(prefix="tilesight-stage0-calibration-") as temp:
            copied = Path(temp) / "pack"
            shutil.copytree(pack, copied)
            completed = subprocess.run(
                [
                    sys.executable,
                    str(root / "experiments" / "analyzers" / "rebuild_work_cost_profile.py"),
                    str(copied),
                ],
                check=False,
                capture_output=True,
                text=True,
            )
            if completed.returncode != 0:
                errors.append(
                    "calibration rebuild failed: "
                    + (completed.stderr.strip() or completed.stdout.strip())[:500]
                )
            elif _json_files(copied) != before:
                errors.append("calibration rebuild changed canonical JSON content")

            tampered = Path(temp) / "tampered"
            shutil.copytree(pack, tampered)
            tampered_payload = tampered / source.path
            raw = _load(tampered_payload)
            raw["effective_device_bandwidth_bytes_per_s"] *= 0.99
            tampered_payload.write_text(
                json.dumps(raw, indent=2, sort_keys=True) + "\n", encoding="utf-8"
            )
            try:
                load_work_cost_profile(tampered / "manifest.json")
            except ValueError:
                pass
            else:
                errors.append("loader accepted a tampered calibration payload")
    except Exception as error:  # noqa: BLE001 - gate must report all boundary faults
        errors.append(f"{type(error).__name__}: {error}")

    result = {
        "status": "failed" if errors else "complete",
        "calibration_id": CALIBRATION_ID,
        "errors": errors,
    }
    print(json.dumps(result, indent=2, sort_keys=True))
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
