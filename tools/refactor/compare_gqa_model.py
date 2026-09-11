"""Bounded CPU comparison of captured GQA Work and operation phase costs."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]


def observation(frozen=False):
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(ROOT / "src"))
    if frozen:
        from run_frozen_tests import FrozenProduction
        sys.meta_path.insert(0, FrozenProduction())
    from tilesight_for_tilelang.vnext_codec import decode_analysis_plan_bundle
    from tilesight_for_tilelang.source_dag import SourceDAG, assess_source_dag, assess_periodic_readiness
    from tilesight_for_tilelang.source_work import project_source_work
    from tilesight_for_tilelang.serialization import to_jsonable
    from tilesight_for_tilelang.backends.tilesight_h200.operation_costs import bind_source_operation_costs

    payload = json.loads((ROOT / "tests/fixtures/refactor/gqa-typed-copy-bundle.json").read_text(encoding="utf-8"))
    bundle = decode_analysis_plan_bundle(payload)
    source = SourceDAG(bundle, assess_source_dag(bundle), assess_periodic_readiness(bundle), None, None)
    work = project_source_work(source)
    operation = bind_source_operation_costs(source, source_work=work)
    return {"work": to_jsonable(work), "operation": operation.payload()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--observe", choices=("current", "frozen"))
    args = parser.parse_args()
    if args.observe:
        print(json.dumps(observation(args.observe == "frozen"), sort_keys=True, separators=(",", ":")))
        return
    values = {}
    for mode in ("frozen", "current"):
        result = subprocess.run([sys.executable, "-X", "utf8", __file__, "--observe", mode], cwd=ROOT, capture_output=True, text=True, encoding="utf-8", check=True, timeout=60)
        values[mode] = json.loads(result.stdout)
    if values["current"] != values["frozen"]:
        changed = [key for key in values["frozen"] if values["frozen"][key] != values["current"][key]]
        raise AssertionError("GQA model projection differs from 2357b769: " + ", ".join(changed))
    digests = {key: hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest() for key, value in values["frozen"].items()}
    print(json.dumps({"status": "pass", "baseline": "2357b769", "projection_digests": digests}, sort_keys=True))


if __name__ == "__main__":
    main()
