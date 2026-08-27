"""Verify the installed wheel without importing from the source checkout."""

from __future__ import annotations

import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import sysconfig


EXPECTED_EXPORTS = {
    "AdapterProfileReport",
    "Diagnostic",
    "KernelEntry",
    "ProfileOutcome",
    "profile",
    "profile_primfunc",
    "profile_tilelang_kernel",
}
EXPECTED_PACK = "h200-sm90a-1500mhz-v3"
EXPECTED_MANIFEST_DIGEST = (
    "6d694f314175688fe2f08936e3a74aa324bd8621c5601ae2eda1d8b3c23c5a80"
)


def main() -> None:
    import tilesight_for_tilelang as package
    from tilesight_for_tilelang.calibration_registry import default_calibration_registry

    package_path = Path(package.__file__).resolve()
    source_root_text = os.environ.get("CI_SOURCE_ROOT")
    if source_root_text:
        source_root = Path(source_root_text).resolve()
        source_package = source_root / "src" / "tilesight_for_tilelang"
        if package_path.is_relative_to(source_package):
            raise AssertionError(f"import resolved to source checkout: {package_path}")

    distribution_version = importlib.metadata.version("tilesight-for-tilelang")
    if distribution_version != package.__version__:
        raise AssertionError(
            f"metadata/package version mismatch: {distribution_version} != {package.__version__}"
        )
    if set(package.__all__) != EXPECTED_EXPORTS:
        raise AssertionError(f"unexpected stable exports: {package.__all__!r}")

    registry = default_calibration_registry()
    pack = registry.resolve(EXPECTED_PACK)
    if pack.manifest_digest != EXPECTED_MANIFEST_DIGEST:
        raise AssertionError(f"unexpected manifest digest: {pack.manifest_digest}")
    if len(pack.entries) != 7:
        raise AssertionError(f"unexpected calibration entry count: {len(pack.entries)}")

    executable = shutil.which("tilesight-tilelang")
    if executable is None:
        scripts = Path(sysconfig.get_path("scripts"))
        candidates = (scripts / "tilesight-tilelang", scripts / "tilesight-tilelang.exe")
        executable = next((str(item) for item in candidates if item.is_file()), None)
    if executable is None:
        raise AssertionError("installed console script was not found on PATH")
    completed = subprocess.run(
        [executable, "--help"],
        check=False,
        capture_output=True,
        text=True,
    )
    if completed.returncode != 0 or "profile" not in completed.stdout:
        raise AssertionError(
            f"installed CLI smoke test failed ({completed.returncode}): {completed.stderr}"
        )

    print(
        json.dumps(
            {
                "distribution_version": distribution_version,
                "package_path": str(package_path),
                "stable_exports": sorted(package.__all__),
                "calibration_pack": pack.pack_id,
                "calibration_entries": len(pack.entries),
                "manifest_digest": pack.manifest_digest,
                "console_script": executable,
                "python": sys.executable,
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
