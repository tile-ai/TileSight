"""Compare current public behavior with pre-migration immutable CPU oracles."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from capture_baseline import ROOT, canonical, observations


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--with-gqa", action="store_true", help="also strictly roundtrip the captured 172-phase graph")
    args = parser.parse_args()
    directory = ROOT / "tests/fixtures/refactor"
    payloads = json.loads((directory / "source-reports.json").read_text(encoding="utf-8"))
    expected = json.loads((directory / "oracle.json").read_text(encoding="utf-8"))
    actual = observations(payloads)
    differences = [key for key in expected if canonical(actual[key]) != canonical(expected[key])]
    if differences:
        raise AssertionError("frozen behavior changed: " + ", ".join(differences))
    if args.with_gqa:
        from tilesight_for_tilelang.vnext_codec import decode_analysis_plan_bundle, encode_analysis_plan_bundle
        payload = json.loads((directory / "gqa-typed-copy-bundle.json").read_text(encoding="utf-8"))
        if encode_analysis_plan_bundle(decode_analysis_plan_bundle(payload)) != payload:
            raise AssertionError("captured GQA bundle changed")
    print(json.dumps({"status": "pass", "oracle_groups": list(expected), "gqa_roundtrip": args.with_gqa}))


if __name__ == "__main__":
    main()
