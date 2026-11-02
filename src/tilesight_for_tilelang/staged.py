"""Explicit staged model route. Legacy translate/emit are never invoked here."""
from dataclasses import dataclass, field
import time
import json
from .progress import fact


@dataclass
class StagedProfile:
    table: object = None
    binding: object = None
    stages: dict = field(default_factory=dict)
    work_report: dict = field(default_factory=dict)
    projection_report: dict = field(default_factory=dict)
    ws_workload_report: dict = field(default_factory=dict)
    ws_count_report: dict = field(default_factory=dict)
    ws_projection_report: tuple = ()
    pipeline_output_report: dict = field(default_factory=dict)
    failure: dict | None = None
    backend_revision: str | None = None

    def payload(self):
        result = self.binding.result if self.binding else None
        launch = result.launches['main'] if result is not None else None
        return {'schema': 'tilesight-staged-analysis/v1', 'model_route': 'staged',
            'status': 'failed' if self.failure else 'complete' if result is not None else 'pending',
            'passes': self.stages, 'failure': self.failure, 'backend_revision': self.backend_revision,
            'workload': self.work_report, 'instance_projection': self.projection_report,
            'ws_workload': self.ws_workload_report,
            'ws_task_counts': self.ws_count_report,
            'ws_projection': self.ws_projection_report,
            'pipeline_output': self.pipeline_output_report,
            'program_table': self.table.payload() if self.table else None,
            'table_digest': self.table.digest if self.table else None,
            'consumed_table_digest': self.binding.table_digest if self.binding else None,
            'requirements': fact(self.binding.requirements) if self.binding else [],
            'assumptions': fact(self.binding.assumptions) if self.binding else [],
            'operation_ids': dict(self.binding.operation_ids or {}) if self.binding else {},
            'scheduling': scheduling_summary(result),
            'estimate': {'kernel_body_s': launch.kernel_body_s, 'residency': 1} if launch else None}


def scheduling_summary(result):
    """Expose public solver bounds without duplicating the schedule witness."""
    if result is None:
        return []
    return [dict(region=path, groups=[dict(work_group_id=g.work_group_id,
        trip_count=g.trip_count, total_s=g.total_s, estimate_scope=g.estimate_scope,
        ii={k:v for k,v in g.ii.to_dict().items() if k != 'witness'}
        if g.ii is not None else None) for g in region.groups])
        for path, region in result.regions.items()]


def profile_staged_request(kernel, *, tilesight_source_root=None, arch='H200_SXM',
                           arch_profile='set_to_microbench', inner_loop_mode='cap16', table_only=False):
    from .entry import resolve
    from .capture import capture
    from .semantics.context import input_context
    from .semantics.structure import extract_structure
    from .semantics.structure_pass import normalize_structure
    from .semantics.branch_selection import select_branches
    from .semantics.workload import extract_operation_work
    from .semantics.workload.binding import bind_source_work, source_work_report
    from .semantics.workload.projection import project_instance_work
    from .semantics.scheduling_plan.instance_inputs import instance_inputs
    from .semantics.operand_projection import project_operands
    from .semantics.launch_projection import project_launch
    from .semantics.scheduling_plan import normalize_execution_structure, analyze_pipeline_scopes
    from .semantics.scheduling_plan.composition import reduce_regions
    from .semantics.scheduling_plan.composition.chains import analyze_chains
    from .semantics.scheduling_plan.composition.assembly import assemble_chains
    from .semantics.scheduling_plan.composition.program_table.finalize import finalize_program
    from .semantics.program_binding.analysis import analyze_table
    from . import backend
    profile = StagedProfile()
    current = 'entry'
    def run(name, fn):
        nonlocal current
        current = name
        start = time.perf_counter()
        value = fn()
        profile.stages[name] = {'execution_status': 'completed', 'elapsed_seconds': time.perf_counter() - start}
        return value
    try:
        resolved = run('entry', lambda: resolve(kernel))
        captured = run('capture', lambda: capture(resolved.prim_func, target_arch=kernel.target_arch,
                                                 pass_configs=dict(resolved.pass_configs)))
        launch, launch_issues = run('launch-facts', lambda: project_launch(captured.device, dict(kernel.bindings)))
        context, records, issues = input_context(captured.planned, dict(kernel.bindings), require_complete=False)
        structure = run('structure', lambda: normalize_structure(extract_structure(captured.planned.body), context,
            compiler_layout_facts=captured.shared_layout_facts))
        selected = run('selection', lambda: select_branches(structure))
        work = run('workload', lambda: bind_source_work(selected, extract_operation_work(selected)))
        profile.work_report = source_work_report(work)
        p1 = run('P1', lambda: normalize_execution_structure(selected, inner_loop_mode=inner_loop_mode))
        from .semantics.workload.ws_counts import project_ws_counts, count_report
        ws_counts = run('ws-task-counts', lambda: project_ws_counts(work,p1))
        profile.ws_count_report = count_report(ws_counts)
        from .semantics.workload.ws_ledger import project_ws_work, ledger_report
        ws_work = run('ws-workload', lambda: project_ws_work(work, p1))
        profile.ws_workload_report = ledger_report(ws_work)
        from .semantics.workload.ws_counts.means import prepare_average_work
        ws_scopes = {s.scope_id:s for s in p1.ws_scopes}
        ws_ledgers = {w.scope_id:w for w in ws_work}
        ws_averages = run('ws-average-work', lambda: {
            c.scope_id:prepare_average_work(ws_scopes[c.scope_id],c,ws_ledgers[c.scope_id]) for c in ws_counts})
        profile.ws_count_report = count_report(tuple(a.counts for a in ws_averages.values()))
        inputs = instance_inputs(p1)
        projected_work = run('instance-work', lambda: project_instance_work(work, inputs))
        operands = run('instance-operands', lambda: project_operands(p1, inputs))
        profile.projection_report = {'work': fact(projected_work), 'operands': fact(operands)}
        p2 = run('P2', lambda: analyze_pipeline_scopes(p1))
        from dataclasses import replace
        from .semantics.ws_projection.binding import attach_workload
        p2 = run('P2-workload-binding', lambda: replace(p2,ws_plans=tuple(
            attach_workload(p,ws_scopes[p.scope_id],ws_ledgers[p.scope_id],ws_averages[p.scope_id]) for p in p2.ws_plans)))
        from .semantics.ws_projection.timing import project_timing
        ws_timing = run('ws-timing-table', lambda: tuple(project_timing(p, ws_ledgers[p.scope_id], work, p1)
                                                       for p in p2.ws_plans))
        profile.ws_projection_report = tuple(p.report for p in ws_timing)
        from .semantics.scheduling_plan.pipeline_output import assemble_pipeline_output, pipeline_output_report
        output = run('P2-output', lambda: assemble_pipeline_output(p2, ws_timing))
        profile.pipeline_output_report = pipeline_output_report(output)
        a = run('P3-A', lambda: reduce_regions(output))
        b = run('P3-B', lambda: analyze_chains(a))
        c = run('P3-C', lambda: assemble_chains(a, b))
        ledger = tuple(
            (name, json.dumps(fact(value), sort_keys=True)) for name, value in (
                ('input_issues', issues), ('input_bindings', records), ('structure_issues', structure.issues),
                ('branch_selections', selected.selections), ('P1_branch_selections', p1.selected.selections),
                ('workload_inherited_issues', work.inherited_issues), ('launch_source', captured.device)))
        profile.table = run('program-table', lambda: finalize_program(c, projected_work, operands, launch,
            ledger=ledger, launch_issues=launch_issues))
        if not table_only:
            ts = backend.load(tilesight_source_root)
            profile.backend_revision = ts.revision
            profile.binding = run('analyze', lambda: analyze_table(profile.table, ts, backend.arch(ts, arch, arch_profile)))
    except Exception as error:
        profile.failure = {'stage': current, 'type': type(error).__name__, 'message': str(error)}
        profile.stages[current] = {'execution_status': 'failed'}
    return profile
