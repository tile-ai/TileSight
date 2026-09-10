"""Re-run the public source profiler without changing costs or measured data."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from collections.abc import Mapping
from pathlib import Path

from verify_large_kernel_structure import construct


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--case")
    args = parser.parse_args()
    from tilesight_for_tilelang._tileops.entry_provider import (
        SUPPORTED_TILEOPS_REVISION,
        TileOpsEntryProviderV1,
    )
    from tilesight_for_tilelang.source_profile import profile_source_primfunc

    root = Path(__file__).resolve().parents[1]
    sources = {
        path.relative_to(root).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted((root / "src").rglob("*.py"))
    }
    args.output.mkdir(parents=True, exist_ok=True)
    for case in json.loads(args.manifest.read_text())["cases"]:
        if args.case and case["case_id"] != args.case:
            continue
        if case["kernel_builder"].endswith(".NegFwdKernel"):
            continue  # Frozen runtime correctness failure; not silently replaced.
        started = time.monotonic()
        record = {"case": case, "adapter_source_file_sha256": sources}
        try:
            kernel = construct(case)
            resolution = TileOpsEntryProviderV1(
                tileops_revision=SUPPORTED_TILEOPS_REVISION
            ).resolve(kernel)
            if resolution.status != "single":
                raise ValueError(f"entry: {resolution.status}")
            candidate = resolution.candidates[0]
            parameters = {
                key: value
                for key, value in vars(kernel).items()
                if type(value) in {int, bool, str}
            }
            parameters.update(kernel.config)
            parameters.update(candidate.builder_kwargs)
            record["parameters"] = parameters
            record["primfunc_script_sha256"] = hashlib.sha256(
                candidate.prim_func.script().encode("utf-8")
            ).hexdigest()
            profile = profile_source_primfunc(
                candidate.prim_func,
                kernel_id=case["case_id"],
                model_parameters=parameters,
                specialization=parameters,
            )
            record["profile"] = profile.payload()
            result = record["profile"]["results"]["kernel_body_latency"]
        except Exception as error:  # noqa: BLE001 - preserve each experiment failure
            record["error"] = {"type": type(error).__name__, "message": str(error)}
            result = record["error"]
        record["model_wall_time_s"] = time.monotonic() - started

        def encode(value):
            if isinstance(value, Mapping):
                return dict(value)
            raise TypeError(type(value).__name__)

        (args.output / f"{case['case_id']}.json").write_text(
            json.dumps(record, indent=2, sort_keys=True, default=encode) + "\n",
            encoding="utf-8",
        )
        print(json.dumps({"case": case["case_id"], "result": result}), flush=True)


if __name__ == "__main__":
    main()
