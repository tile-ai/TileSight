"""Verify Stage-6 result contracts and Work profile from a fresh wheel install."""

from __future__ import annotations

import argparse
import json
from hashlib import sha256
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--install-root", type=Path, required=True)
    parser.add_argument("--wheel", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()

    from tilesight_for_tilelang.lowering import (
        PeriodicScheduleSummary,
        build_stage6_lowering_results,
        costs,
    )
    from tilesight_for_tilelang.lowering import results as result_module

    install_root = arguments.install_root.resolve()
    wheel_path = arguments.wheel.resolve()
    module_paths = {
        "costs": Path(costs.__file__).resolve(),
        "results": Path(result_module.__file__).resolve(),
    }
    profile_path = costs.default_work_cost_profile_path()
    profile = costs.load_work_cost_profile(profile_path)
    errors: list[str] = []
    for name, path in module_paths.items():
        if not path.is_relative_to(install_root):
            errors.append(f"{name} module escaped install root: {path}")
    if not profile_path.is_relative_to(install_root):
        errors.append(f"profile escaped install root: {profile_path}")
    if not callable(build_stage6_lowering_results):
        errors.append("Stage-6 lowering entry is not callable")
    summary = PeriodicScheduleSummary(
        region_id="wheel.contract",
        selected_ii_s=1.0e-9,
        best_ii_s=1.0e-9,
        worst_ii_s=1.0e-9,
        resource_ii_s=1.0e-9,
        recurrence_ii_s=0.0,
        credit_ii_s=0.0,
        search_complete=True,
        endpoint_scope="model_exhaustive",
        phase_starts=(("phase", 0.0),),
        resource_orders=(("resource", ("phase",)),),
    )
    held_out = tuple(
        source
        for source in profile.sources
        if dict(source.provenance).get("kind") == "held_out_validation"
    )
    report = {
        "schema_version": "dag-lowering-stage6-wheel-install-check/v1",
        "status": "passed" if not errors else "failed",
        "wheel": {
            "filename": wheel_path.name,
            "size_bytes": wheel_path.stat().st_size,
            "sha256": sha256(wheel_path.read_bytes()).hexdigest(),
        },
        "module_paths": {name: str(path) for name, path in module_paths.items()},
        "profile_path": str(profile_path),
        "profile_id": profile.profile_id,
        "profile_digest": profile.profile_digest,
        "model_count": len(profile.models),
        "source_count": len(profile.sources),
        "held_out_source_count": len(held_out),
        "result_contract_smoke": {
            "region_id": summary.region_id,
            "selected_ii_s": summary.selected_ii_s,
            "endpoint_scope": summary.endpoint_scope,
        },
        "errors": errors,
    }
    rendered = json.dumps(report, indent=2, sort_keys=True) + "\n"
    arguments.output.write_text(rendered, encoding="utf-8")
    print(rendered, end="")
    return 0 if not errors else 1


if __name__ == "__main__":
    raise SystemExit(main())
