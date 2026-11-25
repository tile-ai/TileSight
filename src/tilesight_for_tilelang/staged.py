"""Legacy P1-P3 entry; shared result lives at the Program boundary."""
import time
import json
from .progress import fact
from .semantics.program_binding.profile import AnalysisProfile as StagedProfile, scheduling_summary


def profile_staged_request(kernel, *, tilesight_source_root=None, arch='H200_SXM',
                           arch_profile='set_to_microbench', inner_loop_mode='cap16', table_only=False,
                           prim_func=None, schedule_backend='tilesight', timeline_options=None):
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
    from .semantics.scheduling_plan.composition.program_table.finalize import build_program_draft
    from .semantics.program_binding.analysis import analyze_table
    from . import backend
    profile = StagedProfile(arch_name=arch, arch_profile=arch_profile,
                            backend_source_root=tilesight_source_root, schedule_backend=schedule_backend)
    current = 'entry'
    def run(name, fn):
        nonlocal current
        current = name
        start = time.perf_counter()
        value = fn()
        profile.stages[name] = {'execution_status': 'completed', 'elapsed_seconds': time.perf_counter() - start}
        return value
    try:
        def entry():
            if prim_func is None:
                resolved = resolve(kernel)
                return resolved.prim_func, dict(resolved.pass_configs)
            return prim_func, dict(kernel.pass_configs or {})
        source, pass_configs = run('entry', entry)
        captured = run('capture', lambda: capture(source, target_arch=kernel.target_arch,
                                                  pass_configs=pass_configs, device_kernel=kernel.device_kernel))
        launch, launch_issues = run('launch-facts', lambda: project_launch(captured.device, dict(kernel.bindings)))
        from .runtime_identity import capture_identity
        profile.identity = capture_identity(kernel, captured, launch)
        context, records, issues = input_context(captured.planned, dict(kernel.bindings), require_complete=False)
        structure = run('structure', lambda: normalize_structure(extract_structure(captured.planned.body), context,
            compiler_layout_facts=captured.shared_layout_facts))
        selected = run('selection', lambda: select_branches(structure))
        work = run('workload', lambda: bind_source_work(selected, extract_operation_work(selected)))
        profile.work_report = source_work_report(work)
        p1 = run('P1', lambda: normalize_execution_structure(selected, inner_loop_mode=inner_loop_mode))
        from .semantics.workload.instance_projection import build_instance_work_projection
        work_projection = run('instance-work-projection', lambda: build_instance_work_projection(p1))
        inputs = instance_inputs(p1, work_projection)
        projected_work = run('instance-work', lambda: project_instance_work(work, inputs))
        operands = run('instance-operands', lambda: project_operands(p1, inputs))
        profile.projection_report = {'lineage': fact(work_projection),
                                     'work': fact(projected_work),
                                     'operands': fact(operands)}
        p2 = run('P2', lambda: analyze_pipeline_scopes(p1))
        from .semantics.ws_projection.stage import project_ws_pipeline
        ws_stage = run('WS-projection', lambda: project_ws_pipeline(work, p1, p2))
        p2 = ws_stage.analysis
        ws_timing = ws_stage.timings
        from .semantics.workload.ws_counts import count_report
        from .semantics.workload.ws_ledger import ledger_report
        profile.ws_count_report = count_report(tuple(
            average.counts for average in ws_stage.averages.values()))
        profile.ws_workload_report = ledger_report(ws_stage.ledgers)
        profile.ws_projection_report = tuple(projection.report for projection in ws_timing)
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
        draft = run('program-draft', lambda: build_program_draft(c, projected_work, operands, launch,
            ledger=ledger, launch_issues=launch_issues))
        from .semantics.scheduling_plan.composition.operation_graph import normalize_operation_graph
        prepared, _ = run('operation-graph-normalization', lambda: normalize_operation_graph(draft))
        from .semantics.scheduling_plan.composition.tile_work_binding import (
            bind_tile_work, close_program, tile_work_binding_report)
        tile_work = run('tile-work-binding', lambda: bind_tile_work(prepared))
        profile.tile_work_report = tile_work_binding_report(tile_work)
        profile.table = run('program-table', lambda: close_program(prepared, tile_work))
        if not table_only:
            from .semantics.scheduling_plan.composition.program_table.contracts import AnalyzableProgramTable
            if isinstance(profile.table, AnalyzableProgramTable):
                ts = backend.load(tilesight_source_root, schedule_backend=schedule_backend)
                profile.backend_revision = ts.revision
                profile.schedule_backend = schedule_backend
                profile.binding = run('analyze', lambda: analyze_table(
                    profile.table, ts, backend.arch(ts, arch, arch_profile),
                    schedule_backend=schedule_backend, timeline_options=timeline_options))
            else:
                from .semantics.program_binding.analysis import BoundAnalysis
                profile.binding = run('analyze', lambda: BoundAnalysis(
                    profile.table.digest, requirements=profile.table.requirements,
                    assumptions=profile.table.assumptions))
    except Exception as error:
        profile.failure = {'stage': current, 'type': type(error).__name__, 'message': str(error)}
        profile.stages[current] = {'execution_status': 'failed'}
    return profile


def profile_staged_primfunc(prim_func, *, target_arch='sm_90a', pass_configs=None,
                            bindings=None, name='primfunc', device_kernel=None, **options):
    """Run the staged route on an already constructed, audited PrimFunc."""
    from .entry import KernelRequest
    request = KernelRequest(name, '<primfunc>', {}, {}, target_arch,
                            dict(pass_configs or {}), dict(bindings or {}), device_kernel=device_kernel)
    return profile_staged_request(request, prim_func=prim_func, **options)
