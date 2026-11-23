"""Replay a closed S7 table without importing TileLang or re-running the frontend."""
import argparse
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('table', type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--arch', default='H200_SXM')
    parser.add_argument('--schedule-backend', choices=('tilesight', 'event_timeline'), default='tilesight')
    parser.add_argument('--tilesight-source-root')
    parser.add_argument('--timeline-timeout', type=float, default=120.)
    parser.add_argument('--report-bundle', action='store_true', help='also emit HTML, CSV and native Perfetto traces')
    args = parser.parse_args()
    from tilesight_for_tilelang import backend
    from tilesight_for_tilelang.semantics.scheduling_plan.composition.program_table.contracts import AnalyzableProgramTable
    from tilesight_for_tilelang.semantics.program_binding.analysis import analyze_table
    from tilesight_for_tilelang.progress import fact
    started = time.monotonic()
    payload = json.loads(args.table.read_text(encoding='utf-8'))
    table = AnalyzableProgramTable.from_payload(payload.get('program_table', payload))
    record = dict(schedule_backend=args.schedule_backend, table_digest=table.digest)
    args.output.mkdir(parents=True, exist_ok=False)
    try:
        ts = backend.load(args.tilesight_source_root, schedule_backend=args.schedule_backend)
        record['backend_revision'] = ts.revision
        binding = analyze_table(table, ts, backend.arch(ts, args.arch), schedule_backend=args.schedule_backend,
            timeline_options={'timeout_s': args.timeline_timeout} if args.schedule_backend == 'event_timeline' else None)
        record.update(status='complete', latency_s=binding.result.program.total_s)
        (args.output/'analyze.json').write_text(json.dumps(fact(binding.result), indent=1), encoding='utf-8')
        if binding.timelines:
            (args.output/'event-timelines.json').write_text(json.dumps(binding.timelines), encoding='utf-8')
        if args.report_bundle:
            from tilesight_for_tilelang.staged import StagedProfile
            from tilesight_for_tilelang.semantics.program_binding.reporting import write_staged_bundle
            profile = StagedProfile(table=table, binding=binding, backend_revision=ts.revision,
                                    schedule_backend=args.schedule_backend)
            write_staged_bundle(profile, args.output/'report')
    except Exception as error:
        import traceback
        record.update(status='failed', error=type(error).__name__, message=str(error), traceback=traceback.format_exc())
    record['seconds'] = time.monotonic() - started
    (args.output/'result.json').write_text(json.dumps(record, indent=1), encoding='utf-8')
    print(json.dumps(record))
    return 0 if record['status'] == 'complete' else 1


if __name__ == '__main__':
    raise SystemExit(main())
