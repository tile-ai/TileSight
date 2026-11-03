from dataclasses import dataclass
from types import SimpleNamespace as NS

from tilesight_for_tilelang.semantics.ws_projection.stage import project_ws_pipeline


@dataclass(frozen=True)
class Analysis:
    ws_plans: tuple


def test_shared_ws_projection_stage_binds_and_projects_each_scope(monkeypatch):
    from tilesight_for_tilelang.semantics.workload import ws_counts
    from tilesight_for_tilelang.semantics.workload import ws_ledger
    from tilesight_for_tilelang.semantics.workload.ws_counts import means
    from tilesight_for_tilelang.semantics.ws_projection import binding, timing

    scope = NS(scope_id='ws:0')
    count = NS(scope_id='ws:0')
    ledger = NS(scope_id='ws:0')
    average = NS(counts=('average-count',))
    plan = NS(scope_id='ws:0', state='raw')
    bound = NS(scope_id='ws:0', state='bound')
    projected = NS(scope_id='ws:0', state='projected')
    work = object()
    execution = NS(ws_scopes=(scope,))

    monkeypatch.setattr(ws_counts, 'project_ws_counts', lambda actual_work, actual_execution: (count,))
    monkeypatch.setattr(ws_ledger, 'project_ws_work', lambda actual_work, actual_execution: (ledger,))
    monkeypatch.setattr(means, 'prepare_average_work',
                        lambda actual_scope, actual_count, actual_ledger: average)
    monkeypatch.setattr(binding, 'attach_workload',
                        lambda actual_plan, actual_scope, actual_ledger, actual_average: bound)
    monkeypatch.setattr(timing, 'project_timing',
                        lambda actual_plan, actual_ledger, actual_work, actual_execution: projected)

    result = project_ws_pipeline(work, execution, Analysis((plan,)))

    assert result.analysis.ws_plans == (bound,)
    assert result.counts == (count,)
    assert result.ledgers == (ledger,)
    assert result.averages == {'ws:0': average}
    assert result.timings == (projected,)
