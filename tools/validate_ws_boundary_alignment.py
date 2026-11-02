"""Inspect GQA boundary associations before enabling periodic timing conversion.

This is an acceptance probe, not a kernel-specific production dispatch path.
Run in the native TileLang environment; no GPU or loop expansion is needed.
"""
import argparse
import json
from pathlib import Path
from unittest.mock import patch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    from examples.run import request
    from tilesight_for_tilelang.staged import profile_staged_request
    from tilesight_for_tilelang.semantics.ws_projection import periodic
    from tilesight_for_tilelang.progress import fact
    captured = []
    original = periodic.project_periodic

    def inspect(plan, candidate, relations, work, workload, execution):
        result = original(plan, candidate, relations, work, workload, execution)
        alignment = result.boundary_alignment
        if alignment is None:
            return result
        operations = periodic.bind_event_operations(plan, work, workload, execution)
        events = {e.event_id: e for e in plan.events}
        coordinates = {w.event_ref: w for w in work.events}
        def label(identity):
            event = events[identity]
            return dict(event_ref=identity, source_ref=operations[identity].source_id,
                        role=event.role_ref, actor=operations[identity].actor,
                        name=operations[identity].name,
                        expression=str(event.operation.site.expression),
                        expression_path=event.operation.site.expression_path)
        rows = [dict(source=label(m.event_ref), template=label(m.template_ref),
                     schedule_round=m.schedule_round, data_tile_round=m.data_tile_round,
                     basis=m.basis, evidence=m.evidence, pending_checks=m.pending_checks) for m in alignment.matches]
        anchors = [m for m in alignment.matches if m.basis == 'ready_data_coordinate']
        assert len(anchors) == 4 and not alignment.findings
        assert alignment.trip_count == 64
        assert {(m.schedule_round, m.data_tile_round) for m in anchors} == {(0, 0), (64, 63)}
        assert len({events[m.event_ref].role_ref for m in anchors}) == 2
        assert all(sum(s.count for s in coordinates[m.template_ref].coordinates) + 1 == 64 for m in anchors)
        assert sum(m.basis == 'retired_anchor' for m in alignment.matches) == 4
        assert all(operations[m.event_ref].actor == operations[m.template_ref].actor for m in alignment.matches)
        # Association does not modify the P2 graph or allocate a new workload.
        assert result.pipeline is None and result.requirements
        captured.append(dict(scope=plan.scope_id, status='coordinate_association_checked_timing_pending',
                             trip_count=alignment.trip_count, rows=rows,
                             candidates=fact(alignment.candidates), findings=fact(alignment.findings)))
        return result

    with patch.object(periodic, 'project_periodic', inspect):
        profile = profile_staged_request(request('gqa'), table_only=True)
    assert profile.failure is None and len(captured) == 1, profile.failure
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(captured, indent=2), encoding='utf-8')
    print('GQA boundary coordinates checked; address/template conversion and timing remain pending; associations:', len(captured[0]['rows']))


if __name__ == '__main__':
    main()
