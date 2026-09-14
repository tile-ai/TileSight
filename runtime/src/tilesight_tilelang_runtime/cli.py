"""Public NCU runtime commands; joint dependencies are loaded on demand."""

import argparse
from pathlib import Path
import sys

from .contracts import read_json, write_json


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="action", required=True)
    capture = subs.add_parser("capture")
    capture.add_argument("--request", required=True)
    capture.add_argument("--output", required=True)
    capture.add_argument("--ncu", default="ncu")
    capture.add_argument("--timeout", type=int, default=600)
    capture.add_argument("--manifest", help="optional source manifest from prepare; captured in the request")
    imp = subs.add_parser("import")
    imp.add_argument("--csv", required=True)
    imp.add_argument("--request", required=True)
    imp.add_argument("--provenance")
    imp.add_argument("--output", required=True)
    report = subs.add_parser("report")
    report.add_argument("--observation", required=True)
    report.add_argument("--joint")
    report.add_argument("--output", required=True)
    report.add_argument("--thresholds", help="JSON object overriding versioned screening thresholds")
    for name in ("prepare", "joint"):
        command = subs.add_parser(name)
        command.add_argument("--entry", required=True, help="JSON object of profile_source_file keyword arguments")
        command.add_argument("--output", required=True)
        if name == "joint":
            command.add_argument("--observation", required=True)
            command.add_argument("--comparison-reference", help="JSON acquisition reference with explicit provenance; never rescales costs")
    args = parser.parse_args(argv)
    try:
        if args.action == "capture":
            from .collect import capture as run
            request = read_json(args.request)
            if args.manifest:
                manifest = read_json(args.manifest)
                if "source_manifest" in request and request["source_manifest"] != manifest:
                    raise ValueError("request contains a different source manifest")
                request["source_manifest"] = manifest
            result = run(request, args.output, ncu=args.ncu, timeout=args.timeout)
            print(result["status"])
            return 1 if result["status"] == "failed" else 0
        if args.action == "import":
            from .importer import import_csv
            provenance = read_json(args.provenance) if args.provenance else None
            if provenance is not None and "provenance" in provenance:
                provenance = provenance["provenance"]
            result = import_csv(args.csv, read_json(args.request), provenance=provenance)
        elif args.action == "prepare":
            from .joint import prepare_manifest
            entry = read_json(args.entry)
            result = prepare_manifest(entry)
        elif args.action == "joint":
            from .joint import run_joint
            result = run_joint(read_json(args.observation), read_json(args.entry), comparison_reference=read_json(args.comparison_reference) if args.comparison_reference else None)
        else:
            from .report import build_report, export_report
            result = build_report(read_json(args.observation), read_json(args.joint) if args.joint else None, thresholds=read_json(args.thresholds) if args.thresholds else None)
            print(export_report(result, args.output))
            return 0
        if Path(args.output).exists():
            raise FileExistsError("output already exists: " + args.output)
        write_json(args.output, result)
        print(args.output)
        return 0
    except (OSError, ValueError, RuntimeError, ImportError) as error:
        print(f"{type(error).__name__}: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
