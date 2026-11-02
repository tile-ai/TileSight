"""Intra-CTA task counts, independent of representative-CTA selection."""
from .analysis import build_count_table


def project_ws_counts(workload, execution):
    from ...scheduling_plan.instance_inputs import common_bindings
    common = common_bindings(execution)
    return tuple(build_count_table(scope,workload,common) for scope in execution.ws_scopes)


def count_report(tables):
    from ....progress import fact
    return fact(dict(schema='tilesight-ws-task-counts/v1',
        status='partial' if any(t.status=='partial' for t in tables) else 'complete',
        approximation_scope='intra_CTA_outer_tasks',
        CTA_context='existing_bound_representative_unchanged',
        scheduling_nodes_created=0, protocol_policy='not_averaged',
        timing_binding='not_applied', scopes=tables))
