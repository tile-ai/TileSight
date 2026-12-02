"""S1-S7 orchestration to the common Program and runtime association boundary.

Capture owns runtime identity. The frontend owns semantic analysis. Joint
analysis consumes only the detached table and its original bound Program.
"""
import time

from ..semantics.program_binding.profile import AnalysisProfile


def profile_frontend_request(kernel, *, tilesight_source_root=None, arch='H200_SXM',
                             arch_profile='set_to_microbench', inner_loop_mode='cap16',
                             table_only=False, prim_func=None, schedule_backend='tilesight',
                             timeline_options=None, s4_timeout_seconds=None, residency=None, prepared=None,
                             infer_nvcc=True):
    from ..runtime_identity import capture_identity
    from ..semantics.launch_projection import project_launch
    from ..semantics.program_binding.analysis import analyze_table, BoundAnalysis
    from .. import backend
    from .pipeline import analyze_s3, report
    from .scenarios import select_scenarios
    from .work import bind_work
    from .dependency import analyze_dependencies
    from .assembly import assemble

    profile = AnalysisProfile(model_route='frontend', arch_name=arch, arch_profile=arch_profile,
                              backend_source_root=tilesight_source_root,
                              schedule_backend=schedule_backend)
    current, module = 'entry', None

    def run(name, fn):
        nonlocal current
        current = name
        start = time.perf_counter()
        value = fn()
        profile.stages[name] = dict(execution_status='completed', elapsed_seconds=time.perf_counter()-start)
        return value

    try:
        from ..runtime.preparation import obtain_prepared
        prepared = obtain_prepared(kernel, prepared=prepared, prim_func=prim_func, run=run)
        kernel, captured = prepared.request, prepared.captured
        compile_flags = kernel.compile_flags
        # Physical launch identity must not come from representative CTA selection.
        launch, _ = run('launch-facts', lambda: project_launch(captured.device, dict(kernel.bindings)))
        profile.identity = capture_identity(kernel, captured, launch, compile_flags=compile_flags, execution_input=prepared.execution_input)
        module = run('S1-S3', lambda: analyze_s3(captured.planned, bindings=kernel.bindings,
            device=captured.device, source_digest=captured.planned_sha256,
            shared_read_layouts=captured.shared_read_layouts, global_read_engines=captured.global_read_engines))
        profile.stages.update(module.stages)
        module = run('S4', lambda: select_scenarios(module, s4_timeout_seconds=s4_timeout_seconds))
        module.stages['S4'] = dict(module.stages.get('S4', {}),
            seconds=profile.stages['S4']['elapsed_seconds'])
        # Resolve automatic coarse routing before loading a pinned backend revision.
        scenario = module.scenarios.get('scenario:0', {})
        if scenario.get('analysis_mode'):
            profile.approximation = {k: scenario[k] for k in (
                'analysis_mode', 'trigger', 's4_timeout_seconds', 's4_elapsed_seconds', 'approximations')
                if k in scenario}
            if scenario['analysis_mode'] == 's4_timeout_coarse_serial/v1':
                profile.schedule_backend = 'event_timeline'
                if schedule_backend != 'event_timeline':
                    profile.backend_source_root = None  # event provider's own configured checkout
        module = run('S5', lambda: bind_work(module))
        module.stages['S5'] = dict(status='completed', seconds=profile.stages['S5']['elapsed_seconds'])
        module = run('S6', lambda: analyze_dependencies(module, inner_loop_mode=inner_loop_mode))
        module.stages['S6'] = dict(status='completed', seconds=profile.stages['S6']['elapsed_seconds'],
                                  **module.dependency_plan.coverage)
        from .compiler_cost import infer
        cost_plan = run('NVCC-infer', lambda: infer(module.dependency_plan, enabled=infer_nvcc,
            target_arch=kernel.target_arch, compile_flags=compile_flags))
        profile.compiler_inference = cost_plan.report()
        assembly = run('S7', lambda: assemble(module, compiler_cost=cost_plan))
        module.stages['S7'] = dict(status='completed' if assembly.table is not None else 'pending',
                                  requirements=len(assembly.requirements))
        profile.table = assembly.table if assembly.table is not None else assembly.draft
        profile.binding = BoundAnalysis(profile.table.digest, requirements=assembly.requirements,
            assumptions=assembly.assumptions, schedule_backend=profile.schedule_backend)
        if assembly.table is not None and not table_only:
            ts = run('backend-load', lambda: backend.load(profile.backend_source_root,
                                                         schedule_backend=profile.schedule_backend))
            profile.backend_revision, profile.backend_source_root = ts.revision, str(ts.root)
            profile.binding = run('analyze', lambda: analyze_table(profile.table, ts,
                backend.arch(ts, arch, arch_profile), schedule_backend=profile.schedule_backend,
                timeline_options=timeline_options, residency=residency))
    except Exception as error:
        profile.failure = dict(stage=current, type=type(error).__name__, message=str(error))
        profile.stages[current] = dict(execution_status='failed')
    if module is not None:
        # Compact report avoids serializing the entire native definition graph.
        profile.frontend_report = report(module, details=False)
    return profile


def profile_frontend_primfunc(prim_func, *, target_arch='sm_90a', pass_configs=None,
                             bindings=None, name='primfunc', device_kernel=None, compile_flags=None, **options):
    from ..entry import KernelRequest
    request = KernelRequest(name, '<primfunc>', {}, {}, target_arch,
                            dict(pass_configs or {}), dict(bindings or {}), device_kernel=device_kernel, compile_flags=compile_flags)
    return profile_frontend_request(request, prim_func=prim_func, **options)
