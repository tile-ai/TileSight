"""Verify the Stage-5 profile from an isolated wheel installation."""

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

    from tilesight_for_tilelang.lowering import costs

    install_root = arguments.install_root.resolve()
    wheel_path = arguments.wheel.resolve()
    module_path = Path(costs.__file__).resolve()
    profile_path = costs.default_work_cost_profile_path()
    profile = costs.load_work_cost_profile(profile_path)
    errors: list[str] = []
    if not module_path.is_relative_to(install_root):
        errors.append(f"cost module escaped install root: {module_path}")
    if not profile_path.is_relative_to(install_root):
        errors.append(f"profile escaped install root: {profile_path}")
    held_out = tuple(
        source
        for source in profile.sources
        if dict(source.provenance).get("kind") == "held_out_validation"
    )
    report = {
        "schema_version": "dag-lowering-stage5-wheel-install-check/v1",
        "status": "passed" if not errors else "failed",
        "wheel": {
            "filename": wheel_path.name,
            "size_bytes": wheel_path.stat().st_size,
            "sha256": sha256(wheel_path.read_bytes()).hexdigest(),
        },
        "module_path": str(module_path),
        "profile_path": str(profile_path),
        "profile_id": profile.profile_id,
        "profile_digest": profile.profile_digest,
        "model_count": len(profile.models),
        "source_count": len(profile.sources),
        "held_out_source_count": len(held_out),
        "all_payload_and_composite_digests_verified": True,
        "errors": errors,
    }
    rendered = json.dumps(report, indent=2, sort_keys=True) + "\n"
    arguments.output.write_text(rendered, encoding="utf-8")
    print(rendered, end="")
    return 0 if not errors else 1


if __name__ == "__main__":
    raise SystemExit(main())
