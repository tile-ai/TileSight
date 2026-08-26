"""Verify calibration-pack discovery from an installed wheel.

Run this script outside the repository working directory and without a source
checkout on PYTHONPATH so it exercises ``sys.prefix/share`` discovery.
"""

from __future__ import annotations

import json

from tilesight_for_tilelang.calibration_registry import default_calibration_registry
from tilesight_for_tilelang.gpu_registry import DEFAULT_GPU_REGISTRY


def main() -> None:
    registry = default_calibration_registry()
    gpu = DEFAULT_GPU_REGISTRY.resolve("h200")
    pack = registry.resolve(gpu.default_calibration_pack)
    print(
        json.dumps(
            {
                "available_pack_ids": registry.pack_ids(),
                "default_pack_id": pack.pack_id,
                "manifest_digest": pack.manifest_digest,
                "entry_count": len(pack.entries),
                "source_path": pack.source_path,
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
