"""Fresh Python file/get_tir gate for the pinned dense-WS source pipeline.

This test driver captures the actual public entry's PrimFunc and disallows
TileLang compile/lower. It does not bypass the public entry or replace costs.
"""

import argparse
import hashlib
import json
import platform
import subprocess
import sys
import time
import traceback
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tileops-root", type=Path, required=True)
    parser.add_argument("--tilesight-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--length", type=int, default=8192)
    parser.add_argument("--causal", action="store_true")
    parser.add_argument("--softcap", type=float, default=0.0)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(args.tileops_root.resolve() / "src"))
    import tilelang

    from tilesight_for_tilelang import source_profile
    from tilesight_for_tilelang.vnext_codec import encode_analysis_plan_bundle

    source = args.tileops_root.resolve() / "src/tileops/kernels/attention/gqa_dense.py"
    specialization = {
        "B": 1,
        "H": 16,
        "Hkv": 4,
        "D": 64,
        "is_causal": args.causal,
        "sm_scale": 0.125,
        "softcap": args.softcap,
        "dtype": "float16",
    }
    inputs = {"seq_len_q": args.length, "seq_len_kv": args.length}
    record = {
        "scope": "fresh public Python file entry; get_tir only; no kernel compilation or timing",
        "python": platform.python_version(),
        "tilelang": tilelang.__version__,
        "tilelang_file": tilelang.__file__,
        "specialization": specialization,
        "input_values": inputs,
        "function": "_gqa_dense_ws_kernel.__wrapped__",
        "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
    }
    for name, root in (
        ("tileops", args.tileops_root),
        ("tilesight", args.tilesight_root),
    ):
        if name == "tileops" and not (root / ".git").exists():
            # This archive was relayed from the pinned local checkout. Do not
            # silently accept a different kernel when VCS metadata is absent.
            assert (
                record["source_sha256"]
                == "1bba989b38058510e60cb431c89d74281a9ca6763796e6a82a9a90a72c956c54"
            )
            record["tileops_revision"] = "7435f7411ec797075a9f08c3b6d08f41feb01071"
            record["tileops_revision_evidence"] = (
                "relayed pinned archive; kernel source SHA256 verified, no remote .git"
            )
            continue
        record[name + "_revision"] = subprocess.check_output(
            ["git", "-C", str(root), "rev-parse", "HEAD"], text=True
        ).strip()
    assert record["tileops_revision"] == "7435f7411ec797075a9f08c3b6d08f41feb01071"
    assert record["tilesight_revision"] == "48e4158459bee5df830ae4ab7dda541edaa3dc4d"
    resolve = source_profile.resolve_kernel_entry

    def capture(entry):
        resolved = resolve(entry)
        script = resolved.prim_func.script()
        (args.output / "kernel.tir.txt").write_text(script, encoding="utf-8")
        record["tir_sha256"] = hashlib.sha256(script.encode()).hexdigest()
        return resolved

    started = time.monotonic()
    try:
        with ExitStack() as stack:
            for name in ("compile", "lower"):
                if hasattr(tilelang, name):
                    stack.enter_context(
                        patch.object(
                            tilelang,
                            name,
                            side_effect=AssertionError(
                                "source gate must not call tilelang." + name
                            ),
                        )
                    )
            stack.enter_context(
                patch.object(source_profile, "resolve_kernel_entry", capture)
            )
            profile = source_profile.profile_source_file(
                source,
                function=record["function"],
                factory_args={},
                specialization=specialization,
                input_values=inputs,
                source_root=args.tileops_root.resolve() / "src",
                tilesight_source_root=str(args.tilesight_root.resolve()),
            )
        payload = profile.payload()
        (args.output / "original-bundle.json").write_text(
            json.dumps(
                encode_analysis_plan_bundle(profile.original_source_dag.bundle),
                indent=2,
            ),
            encoding="utf-8",
        )
        (args.output / "profile.json").write_text(
            json.dumps(payload, indent=2), encoding="utf-8"
        )
        (args.output / "bundle.json").write_text(
            json.dumps(
                encode_analysis_plan_bundle(profile.source_dag.bundle), indent=2
            ),
            encoding="utf-8",
        )
        record.update(
            status=profile.status,
            results=payload["results"],
            periodic_status=profile.periodic.status,
            periodic_error=profile.periodic._source_pipeline_error,
        )
    except Exception as exc:  # noqa: BLE001 - gate preserves the complete failure report
        record.update(
            status="error",
            error_type=type(exc).__name__,
            error=str(exc),
            traceback=traceback.format_exc(),
            error_code=getattr(exc, "code", None),
            error_details=getattr(exc, "details", None),
        )
    record["analysis_wall_s"] = time.monotonic() - started
    (args.output / "gate.json").write_text(
        json.dumps(record, indent=2), encoding="utf-8"
    )
    print(json.dumps(record, indent=2), flush=True)
    return 0 if record["status"] == "complete" else 1


if __name__ == "__main__":
    raise SystemExit(main())
