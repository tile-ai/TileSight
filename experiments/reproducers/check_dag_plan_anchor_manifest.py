"""Fail-closed verification for the pinned DAG-lowering design anchors.

This checker reconstructs PrimFuncs from the manifest.  It never rewrites the
expected file; any source, environment, symbol, cardinality, or digest drift is
an error.  Lowering/model statuses are checked by later stage gates, not here.
"""

# This checker is an audit boundary: dependency and source-reconstruction
# failures must become stable report entries, irrespective of exception class.
# ruff: noqa: BLE001

from __future__ import annotations

import argparse
import contextlib
import hashlib
import importlib
import json
import math
import platform
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

SCHEMA_VERSION = "dag-lowering-anchor-manifest/v1"
ADAPTER_AUDIT_PATHS = (
    "src",
    "experiments/reproducers/check_dag_lowering_contract.py",
    "experiments/reproducers/check_dag_plan_anchor_manifest.py",
    "experiments/reproducers/check_dag_plan_public_selection.py",
    "tests",
    "tests/fixtures/historical-baselines/dag-lowering-anchor-manifest-v1.json",
    "experiments/data/historical-baselines/dag-lowering-contract-v1.json",
)
EXTERNAL_RUNTIME_PATHS = {
    "tileops_revision": ("src/tileops",),
    "tilesight_revision": ("tilesight",),
    "tilelang_revision": ("tilelang", "3rdparty/tvm/python/tvm"),
}


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--contract", type=Path, required=True)
    parser.add_argument("--adapter-root", type=Path, required=True)
    parser.add_argument("--tileops-root", type=Path, required=True)
    parser.add_argument("--tilesight-root", type=Path, required=True)
    parser.add_argument("--tilelang-root", type=Path, required=True)
    parser.add_argument("--cuda-device", type=int, default=0)
    parser.add_argument("--nvcc", type=Path, default=Path("nvcc"))
    parser.add_argument("--allow-dirty-adapter", action="store_true")
    return parser.parse_args()


def _git_revision(root: Path) -> str:
    result = subprocess.run(
        ["git", "-C", str(root), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip()


def _git_is_ancestor(root: Path, ancestor: str, descendant: str) -> bool:
    result = subprocess.run(
        ["git", "-C", str(root), "merge-base", "--is-ancestor", ancestor, descendant],
        check=False,
        capture_output=True,
        text=True,
    )
    if result.returncode not in (0, 1):
        raise RuntimeError(result.stderr.strip() or "git merge-base failed")
    return result.returncode == 0


def _git_tracked_changes(root: Path) -> tuple[str, ...]:
    result = subprocess.run(
        ["git", "-C", str(root), "status", "--porcelain", "--untracked-files=no"],
        check=True,
        capture_output=True,
        text=True,
    )
    return tuple(line for line in result.stdout.splitlines() if line)


def _git_untracked_changes(
    root: Path, watched_paths: tuple[str, ...]
) -> tuple[str, ...]:
    result = subprocess.run(
        [
            "git",
            "-C",
            str(root),
            "ls-files",
            "--others",
            "--exclude-standard",
            "--",
            *watched_paths,
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    return tuple(f"?? {line}" for line in result.stdout.splitlines() if line)


def _git_audit_changes(
    root: Path, watched_paths: tuple[str, ...]
) -> tuple[str, ...]:
    return _git_tracked_changes(root) + _git_untracked_changes(root, watched_paths)


def _gitlink_revision(root: Path, path: str) -> str:
    result = subprocess.run(
        ["git", "-C", str(root), "ls-tree", "HEAD", path],
        check=True,
        capture_output=True,
        text=True,
    )
    fields = result.stdout.split()
    if len(fields) < 3 or fields[0] != "160000" or fields[1] != "commit":
        raise RuntimeError(f"{path} is not a pinned gitlink: {result.stdout!r}")
    return fields[2]


def _resolve_symbol(name: str) -> Any:
    module_name, attribute = name.rsplit(".", 1)
    return getattr(importlib.import_module(module_name), attribute)


def _is_within(path: Path, root: Path) -> bool:
    try:
        path.resolve().relative_to(root.resolve())
        return True
    except ValueError:
        return False


def _cuda_toolkit_version(nvcc: Path) -> str:
    result = subprocess.run(
        [str(nvcc), "--version"], check=True, capture_output=True, text=True
    )
    match = re.search(r"release\s+(\d+\.\d+)", result.stdout)
    if match is None:
        raise RuntimeError("nvcc output did not contain a CUDA release")
    return match.group(1)


def _tree_digest(root: Path) -> str:
    digest = hashlib.sha256()
    non_runtime_parts = {"__pycache__", "tests", "testing", "examples"}
    files = sorted(
        path
        for path in root.rglob("*.py")
        if not non_runtime_parts.intersection(path.relative_to(root).parts)
    )
    for path in files:
        digest.update(path.relative_to(root).as_posix().encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


def _file_digest(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _primfuncs(value: Any) -> tuple[Any, ...]:
    import tvm
    import tvm.tirx

    if isinstance(value, tvm.tirx.PrimFunc):
        return (value,)
    if isinstance(value, tvm.ir.IRModule):
        return tuple(
            item
            for item in value.functions.values()
            if isinstance(item, tvm.tirx.PrimFunc)
        )
    raise TypeError(f"get_tir returned unsupported object {type(value)!r}")


def _identity(prim_func: Any) -> dict[str, str]:
    import tvm

    script = prim_func.script()
    structural = int(tvm.ir.structural_hash(prim_func)) & ((1 << 64) - 1)
    return {
        "global_symbol": str(prim_func.attrs.get("global_symbol", "main")),
        "script_sha256": hashlib.sha256(script.encode("utf-8")).hexdigest(),
        "structural_hash_u64": str(structural),
    }


def _resolve_case_path(case: dict[str, Any], path: str) -> Any:
    value: Any = case
    for part in path.split("."):
        if not isinstance(value, dict) or part not in value:
            raise KeyError(path)
        value = value[part]
    return value


def _validate_numeric_expectation(
    expected: dict[str, Any],
    *,
    prefix: str,
    scope: str,
    errors: list[str],
) -> None:
    numeric_field = (
        "expected_selected_ii_s"
        if scope == "periodic_dag"
        else "expected_total_s"
    )
    numeric = expected.get(numeric_field)
    relative = expected.get("relative_tolerance")
    absolute = expected.get("absolute_tolerance_s")
    if (
        type(numeric) not in {int, float}
        or not math.isfinite(numeric)
        or numeric <= 0
    ):
        errors.append(f"{prefix}: {numeric_field} must be positive")
    if (
        type(relative) not in {int, float}
        or not math.isfinite(relative)
        or relative <= 0
    ):
        errors.append(f"{prefix}: relative_tolerance must be positive")
    if (
        type(absolute) not in {int, float}
        or not math.isfinite(absolute)
        or absolute < 0
    ):
        errors.append(f"{prefix}: absolute_tolerance_s must be non-negative")
    contexts = expected.get("cost_contexts")
    if not isinstance(contexts, list) or not contexts:
        errors.append(f"{prefix}: cost_contexts must be a non-empty list")
        return
    required = {
        "wave_kind",
        "physical_sm_count",
        "logical_slot_count",
        "active_physical_sms",
        "active_logical_slots",
        "resident_work_units_per_slot",
        "work_units",
        "topology",
        "estimate_scope",
    }
    expected_scope = (
        "calibration_reference" if scope == "periodic_dag" else "official_wave"
    )
    for index, context in enumerate(contexts):
        context_prefix = f"{prefix}.cost_contexts[{index}]"
        if not isinstance(context, dict) or set(context) != required:
            errors.append(f"{context_prefix}: context fields differ from schema")
            continue
        integer_fields = required - {
            "wave_kind",
            "topology",
            "estimate_scope",
        }
        if any(type(context[field]) is not int or context[field] <= 0 for field in integer_fields):
            errors.append(f"{context_prefix}: context counts must be positive integers")
        if not isinstance(context["topology"], dict) or not context["topology"]:
            errors.append(f"{context_prefix}: topology must be a non-empty object")
        if context["estimate_scope"] != expected_scope:
            errors.append(f"{context_prefix}: estimate_scope differs from request scope")


def _validate_expectation_contract(
    manifest: dict[str, Any],
    adapter_contract: dict[str, Any],
    errors: list[str],
) -> None:
    """Reject internally contradictory design expectations.

    This does not claim that analysis/readiness/lowering has run.  The later
    stage runners prove those expectations; this checker only keeps the
    reviewed manifest fail-closed while reconstructing its source anchors.
    """

    legal_scopes = set(adapter_contract["legal_scopes"])
    readiness_states = set(adapter_contract["readiness_states"])
    probe_by_scope = adapter_contract["probe_by_scope"]
    not_ready_probe = adapter_contract["not_ready_probe"]
    for case in manifest["cases"]:
        case_id = case["case_id"]
        if "analysis_expected" not in case:
            errors.append(f"{case_id}: missing analysis_expected")
            continue
        suite = case.get("tilesight_readiness_expected")
        if suite is None:
            errors.append(f"{case_id}: missing tilesight_readiness_expected")
            continue
        requests = suite.get("requests")
        if not isinstance(requests, list) or not requests:
            errors.append(f"{case_id}: readiness suite needs a non-empty requests list")
            continue
        request_ids = [item.get("request_id") for item in requests]
        if any(not isinstance(item, str) or not item for item in request_ids):
            errors.append(f"{case_id}: every readiness request needs a non-empty request_id")
        if len(request_ids) != len(set(request_ids)):
            errors.append(f"{case_id}: duplicate readiness request_id")
        ready_count = 0
        for readiness in requests:
            request_id = readiness.get("request_id", "<missing>")
            state = readiness.get("readiness")
            scope = readiness.get("scope")
            prefix = f"{case_id}.{request_id}"
            if state not in readiness_states:
                errors.append(f"{prefix}: invalid readiness expectation {state!r}")
                continue
            if state == "complete_except_cost":
                ready_count += 1
                if readiness.get("static_assembly") != "passed":
                    errors.append(f"{prefix}: ready request needs static_assembly=passed")
                if scope == "periodic_dag":
                    expected = case.get("periodic_lowering_expected")
                    if expected is None or expected.get("scope") != scope:
                        errors.append(
                            f"{prefix}: periodic readiness needs matching lowering expectation"
                        )
                        expected = {}
                    _validate_numeric_expectation(
                        expected, prefix=prefix, scope=scope, errors=errors
                    )
                    if "region_ids" in readiness:
                        selected_regions = readiness["region_ids"]
                    elif "region_ids_source" in readiness:
                        try:
                            selected_regions = _resolve_case_path(
                                case, readiness["region_ids_source"]
                            )
                        except KeyError:
                            selected_regions = None
                            errors.append(
                                f"{prefix}: unresolved region_ids_source "
                                f"{readiness['region_ids_source']!r}"
                            )
                    else:
                        selected_regions = None
                        errors.append(f"{prefix}: periodic readiness has no region selector")
                    expected_regions = expected.get("region_ids")
                    if expected_regions is None and "region_ids_source" in expected:
                        try:
                            expected_regions = _resolve_case_path(
                                case, expected["region_ids_source"]
                            )
                        except KeyError:
                            errors.append(
                                f"{prefix}: unresolved lowering region_ids_source "
                                f"{expected['region_ids_source']!r}"
                            )
                    if selected_regions != expected_regions:
                        errors.append(
                            f"{prefix}: readiness/lowering periodic selectors differ: "
                            f"{selected_regions!r} != {expected_regions!r}"
                        )
                    periodic_selection = case.get("periodic_selection", {})
                    frozen_regions = periodic_selection.get("region_ids")
                    if frozen_regions is None and "region_id" in periodic_selection:
                        frozen_regions = [periodic_selection["region_id"]]
                    if selected_regions != frozen_regions:
                        errors.append(
                            f"{prefix}: selector differs from frozen periodic selection: "
                            f"{selected_regions!r} != {frozen_regions!r}"
                        )
                    if readiness.get("official_probe") != probe_by_scope[scope]:
                        errors.append(f"{prefix}: periodic readiness has wrong probe contract")
                elif scope == "full_native":
                    expected = case.get("full_native_lowering_expected")
                    if expected is None or expected.get("scope") != scope:
                        errors.append(
                            f"{prefix}: full-native readiness needs matching lowering expectation"
                        )
                        expected = {}
                    _validate_numeric_expectation(
                        expected, prefix=prefix, scope=scope, errors=errors
                    )
                    if not readiness.get("root_region_id"):
                        errors.append(f"{prefix}: full-native readiness has no root region")
                    selected_root = readiness.get("root_region_id")
                    expected_root = expected.get("root_region_id")
                    frozen_root = case.get("native_selection", {}).get("root_region_id")
                    if not (selected_root == expected_root == frozen_root):
                        errors.append(
                            f"{prefix}: full-native roots differ: readiness={selected_root!r}, "
                            f"lowering={expected_root!r}, selection={frozen_root!r}"
                        )
                    if readiness.get("official_probe") != probe_by_scope[scope]:
                        errors.append(f"{prefix}: full-native readiness has wrong probe contract")
                else:
                    if scope not in legal_scopes:
                        errors.append(f"{prefix}: ready request has invalid scope {scope!r}")
            elif state == "not_ready":
                if scope is not None:
                    errors.append(f"{prefix}: not-ready request must not select a scope")
                if readiness.get("official_probe") != not_ready_probe:
                    errors.append(f"{prefix}: not-ready request must not run official probe")
        if ready_count:
            if case.get("model_request") == "not_requested":
                errors.append(
                    f"{case_id}: ready case cannot declare model_request=not_requested"
                )
        else:
            if case.get("model_request") != "not_requested":
                errors.append(
                    f"{case_id}: not-ready case needs model_request=not_requested"
                )
            if "periodic_lowering_expected" in case or "full_native_lowering_expected" in case:
                errors.append(f"{case_id}: not-ready case cannot expect numeric lowering")


def main() -> int:
    args = _arguments()
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    contract = json.loads(args.contract.read_text(encoding="utf-8"))
    adapter_contract = contract["adapter_contract"]
    environment = manifest["environment"]
    roots = {
        "tileops_revision": args.tileops_root,
        "tilesight_revision": args.tilesight_root,
        "tilelang_revision": args.tilelang_root,
    }
    repository_provenance: dict[str, Any] = {}
    errors: list[str] = []
    sys.path.insert(0, str(args.adapter_root / "src"))
    try:
        from tilesight_for_tilelang.dag_lowering_contract import (
            validate_adapter_contract_payload,
        )

        errors.extend(validate_adapter_contract_payload(adapter_contract))
    except Exception as exc:
        errors.append(f"adapter contract: {type(exc).__name__}: {exc}")
    if manifest.get("schema_version") != SCHEMA_VERSION:
        errors.append(
            f"schema_version: expected {SCHEMA_VERSION}, observed "
            f"{manifest.get('schema_version')!r}"
        )
    actual_ids = [case["case_id"] for case in manifest["cases"]]
    expected_ids = list(manifest["capture"]["expected_case_ids"])
    if len(actual_ids) != len(set(actual_ids)):
        errors.append("manifest contains duplicate case_id values")
    if actual_ids != expected_ids:
        errors.append(f"case IDs/order: expected {expected_ids}, observed {actual_ids}")
    expected_requests = manifest["capture"]["expected_request_ids_by_case"]
    for case in manifest["cases"]:
        case_id = case["case_id"]
        actual_request_ids = [
            item.get("request_id")
            for item in case.get("tilesight_readiness_expected", {}).get(
                "requests", []
            )
        ]
        expected_request_ids = expected_requests.get(case_id)
        if actual_request_ids != expected_request_ids:
            errors.append(
                f"{case_id} request IDs/order: expected {expected_request_ids}, "
                f"observed {actual_request_ids}"
            )
    _validate_expectation_contract(manifest, adapter_contract, errors)
    try:
        policy = environment["adapter_revision_policy"]
        anchor = environment["adapter_anchor_revision"]
        current = _git_revision(args.adapter_root)
        if policy != "descendant_of_anchor":
            errors.append(f"unknown adapter_revision_policy {policy!r}")
        elif not _git_is_ancestor(args.adapter_root, anchor, current):
            errors.append(
                f"adapter revision {current} does not descend from anchor {anchor}"
            )
        adapter_tracked_changes = _git_tracked_changes(args.adapter_root)
        adapter_untracked_runtime_changes = _git_untracked_changes(
            args.adapter_root, ADAPTER_AUDIT_PATHS
        )
        adapter_changes = adapter_tracked_changes + adapter_untracked_runtime_changes
        repository_provenance["adapter"] = {
            "root": str(args.adapter_root.resolve()),
            "revision": current,
            "anchor_revision": anchor,
            "revision_policy": policy,
            "tracked_clean": not adapter_tracked_changes,
            "tracked_changes": list(adapter_tracked_changes),
            "runtime_source_clean": not adapter_changes,
            "untracked_runtime_changes": list(adapter_untracked_runtime_changes),
            "watched_paths": list(ADAPTER_AUDIT_PATHS),
            "dirty_override": bool(args.allow_dirty_adapter),
        }
        if adapter_changes and not args.allow_dirty_adapter:
            errors.append(
                "adapter audit source is dirty: " + ", ".join(adapter_changes)
            )
    except Exception as exc:
        errors.append(f"adapter revision policy: {type(exc).__name__}: {exc}")
    for field, root in roots.items():
        try:
            actual = _git_revision(root)
            expected = environment[field]
            tracked_changes = _git_tracked_changes(root)
            watched_paths = EXTERNAL_RUNTIME_PATHS[field]
            untracked_runtime_changes = _git_untracked_changes(root, watched_paths)
            source_changes = tracked_changes + untracked_runtime_changes
            repository_provenance[field.removesuffix("_revision")] = {
                "root": str(root.resolve()),
                "revision": actual,
                "revision_policy": "exact",
                "tracked_clean": not tracked_changes,
                "tracked_changes": list(tracked_changes),
                "runtime_source_clean": not source_changes,
                "untracked_runtime_changes": list(untracked_runtime_changes),
                "watched_paths": list(watched_paths),
            }
            if actual != expected:
                errors.append(f"{field}: expected {expected}, observed {actual}")
            if source_changes:
                errors.append(
                    f"{field} audit source is dirty: " + ", ".join(source_changes)
                )
        except Exception as exc:
            errors.append(f"{field}: {type(exc).__name__}: {exc}")
    try:
        actual_tvm_revision = _gitlink_revision(args.tilelang_root, "3rdparty/tvm")
        expected_tvm_revision = environment["tilelang_tvm_revision"]
        if actual_tvm_revision != expected_tvm_revision:
            errors.append(
                "tilelang_tvm_revision: expected "
                f"{expected_tvm_revision}, observed {actual_tvm_revision}"
            )
    except Exception as exc:
        errors.append(f"tilelang_tvm_revision: {type(exc).__name__}: {exc}")

    # Every imported project must come from the revision-checked root.  Merely
    # checking an unrelated checkout while importing an installed wheel would
    # make the source gate meaningless.
    sys.path[:0] = [
        str(args.adapter_root / "src"),
        str(args.adapter_root),
        str(args.tileops_root / "src"),
        str(args.tilesight_root),
        str(args.tilelang_root),
    ]
    imported: dict[str, Any] = {}
    try:
        with contextlib.redirect_stdout(sys.stderr):
            import tilelang
            import tileops
            import tilesight
            import torch
            import tvm

            import tilesight_for_tilelang
        imported = {
            "tilelang": tilelang,
            "tileops": tileops,
            "tilesight": tilesight,
            "tilesight_for_tilelang": tilesight_for_tilelang,
            "torch": torch,
            "tvm": tvm,
        }
        provenance = {
            "tileops": (Path(tileops.__file__), args.tileops_root),
            "tilesight": (Path(tilesight.__file__), args.tilesight_root),
            "tilesight_for_tilelang": (
                Path(tilesight_for_tilelang.__file__),
                args.adapter_root,
            ),
        }
        for package, (module_path, root) in provenance.items():
            repository_key = "adapter" if package == "tilesight_for_tilelang" else package
            repository_provenance[repository_key]["import_path"] = str(
                module_path.resolve()
            )
            if not _is_within(module_path, root):
                errors.append(
                    f"{package} import escaped pinned root: {module_path} not under {root}"
                )

        # TileLang may be installed editable so its meta-path finder can win
        # over sys.path.  In that case bind the actual imported package to the
        # revision-checked checkout by comparing the complete Python source
        # tree, then bind the loaded native build by file digests.
        imported_tilelang_dir = Path(tilelang.__file__).resolve().parent
        repository_provenance["tilelang"]["import_path"] = str(
            Path(tilelang.__file__).resolve()
        )
        pinned_tilelang_dir = (args.tilelang_root / "tilelang").resolve()
        imported_tree_digest = _tree_digest(imported_tilelang_dir)
        pinned_tree_digest = _tree_digest(pinned_tilelang_dir)
        if imported_tree_digest != pinned_tree_digest:
            errors.append(
                "tilelang imported source tree differs from pinned revision: "
                f"imported={imported_tree_digest}, pinned={pinned_tree_digest}"
            )
        imported_tvm_dir = Path(tvm.__file__).resolve().parent
        tvm_runtime_tree_digest = _tree_digest(imported_tvm_dir)
        expected_tvm_tree_digest = environment["tvm_runtime_python_sha256"]
        if tvm_runtime_tree_digest != expected_tvm_tree_digest:
            errors.append(
                "TVM runtime Python tree differs from captured gitlink build: expected "
                f"{expected_tvm_tree_digest}, observed {tvm_runtime_tree_digest}"
            )
        native_dir = Path(tilelang._LIB_PATH).resolve().parent
        for filename, expected_digest in environment["tilelang_native_artifacts"].items():
            artifact = native_dir / filename
            if not artifact.is_file():
                errors.append(f"tilelang native artifact missing: {artifact}")
                continue
            actual_digest = _file_digest(artifact)
            if actual_digest != expected_digest:
                errors.append(
                    f"tilelang native artifact {filename}: expected {expected_digest}, "
                    f"observed {actual_digest}"
                )

        observed_environment = {
            "python": platform.python_version(),
            "torch": str(torch.__version__),
            "torch_cuda_runtime": str(torch.version.cuda),
            "tilelang_version": str(tilelang.__version__),
            "cuda_toolkit": _cuda_toolkit_version(args.nvcc),
            "capture_gpu": torch.cuda.get_device_name(args.cuda_device),
            "target_arch": "sm_90a"
            if torch.cuda.get_device_capability(args.cuda_device) == (9, 0)
            else f"sm_{torch.cuda.get_device_capability(args.cuda_device)[0]}"
            f"{torch.cuda.get_device_capability(args.cuda_device)[1]}",
        }
        for field, actual in observed_environment.items():
            expected = str(environment[field])
            if actual != expected:
                errors.append(f"{field}: expected {expected}, observed {actual}")
    except Exception as exc:
        errors.append(f"import/environment provenance: {type(exc).__name__}: {exc}")

    expected_count = int(manifest["capture"]["expected_primfunc_count_per_case"])
    observations: list[dict[str, Any]] = []
    for case in manifest["cases"]:
        # TileLang/TileOps constructors may print diagnostics.  Keep stdout a
        # machine-readable JSON channel without parsing or suppressing stderr.
        try:
            with contextlib.redirect_stdout(sys.stderr):
                factory = _resolve_symbol(case["factory_symbol"])
                builder = factory(*case["factory_args"], **case["factory_kwargs"])
                value = builder.get_tir(**case["get_tir_kwargs"])
                primfuncs = _primfuncs(value)
        except Exception as exc:
            errors.append(f"{case['case_id']}: {type(exc).__name__}: {exc}")
            observations.append({"case_id": case["case_id"], "status": "fail"})
            continue
        if len(primfuncs) != expected_count:
            errors.append(
                f"{case['case_id']}: expected {expected_count} PrimFunc, observed {len(primfuncs)}"
            )
            continue
        observed = _identity(primfuncs[0])
        structural_policy = case.get("structural_hash_policy", "strict")
        observations.append(
            {
                "case_id": case["case_id"],
                "structural_hash_policy": structural_policy,
                **observed,
            }
        )
        compared_fields = ["global_symbol", "script_sha256"]
        if structural_policy == "strict":
            compared_fields.append("structural_hash_u64")
        elif structural_policy != "observation_only_free_var_identity_nondeterministic":
            errors.append(
                f"{case['case_id']}: unknown structural_hash_policy {structural_policy!r}"
            )
        for field in compared_fields:
            actual = observed[field]
            expected = str(case[field])
            if actual != expected:
                errors.append(
                    f"{case['case_id']}.{field}: expected {expected}, observed {actual}"
                )

    result = {
        "schema_version": "dag-lowering-anchor-check/v1",
        "status": "pass" if not errors else "fail",
        "imported_modules": {
            name: str(Path(module.__file__).resolve())
            for name, module in imported.items()
            if name != "torch"
        },
        "runtime_provenance": {
            "tilelang_runtime_python_sha256": _tree_digest(
                Path(imported["tilelang"].__file__).resolve().parent
            )
            if "tilelang" in imported
            else None,
            "tvm_runtime_python_sha256": _tree_digest(
                Path(imported["tvm"].__file__).resolve().parent
            )
            if "tvm" in imported
            else None,
        },
        "source_repositories": repository_provenance,
        "observations": observations,
        "errors": errors,
    }
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0 if not errors else 1


if __name__ == "__main__":
    raise SystemExit(main())
