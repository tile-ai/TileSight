"""Profile one TileLang kernel with TileSight.

    from tilesight_for_tilelang import profile_source_file
    result = profile_source_file("kernels/gemm.py", "build_kernel", factory_args={...},
                                 tilesight_source_root="/path/to/TileSight")
    print(result.status, result.payload()["estimate"])

A refused analysis is a result, not an exception: ``status == "refused"`` and
``refusal`` names the missing fact.
"""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional

from . import backend
from .capture import Capture
from .diagnose import POLICY, diagnose, loop_service
from .emit import emit_program
from .entry import KernelRequest
from .errors import Refusal
from .residency import Residency, solve as solve_residency
from .semantics.contracts import EmittedProgram, LoopN, Op, Program
from .semantics.emission import emitted_payload, source_payload, with_residency
from .translate import translate
from .progress import AnalysisProgress, SEMANTIC_STAGES, fact
from .consumer_inputs import model_inputs_available, source_coverage

SCHEMA = "tilesight-tilelang-profile/v1"


@dataclass
class Profile:
    status: str
    request: Dict[str, Any]
    refusal: Optional[Dict[str, str]] = None
    capture: Optional[Capture] = None
    program: Optional[Program] = None
    residency: Optional[Residency] = None
    estimate: Optional[backend.Estimate] = None
    tilesight: Optional[backend.TileSight] = None
    arch_name: str = ""
    arch_profile: str = ""
    context: Dict[str, Any] = field(default_factory=dict)
    observation: Optional[Dict[str, Any]] = None   # joint analysis: measured facts, adopted inputs, steps
    baseline_s: Optional[float] = None               # estimate from compile facts alone (joint analysis)
    notes: List[str] = field(default_factory=list)
    emitted: Optional[EmittedProgram] = None
    progress: AnalysisProgress = field(default_factory=AnalysisProgress)
    stop_after: Optional[str] = None
    structure_report: Optional[Dict[str, Any]] = None
    workload_report: Optional[Dict[str, Any]] = None
    dependency_report: Optional[Dict[str, Any]] = None
    selection_report: Optional[Dict[str, Any]] = None
    execution_structure_report: Optional[Dict[str, Any]] = None
    pipeline_analysis_report: Optional[Dict[str, Any]] = None
    region_layout_report: Optional[Dict[str, Any]] = None
    region_segments_report: Optional[Dict[str, Any]] = None
    region_composition_report: Optional[Dict[str, Any]] = None
    stage_results: Dict[str, Any] = field(default_factory=dict)
    execution_input: Optional[Dict[str, Any]] = None

    @property
    def result(self) -> Any:
        """TileSight's analysis of one CTA per SM (per-op costs, loops, cache, traffic)."""

        return None if self.estimate is None else self.estimate.single

    def payload(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {"schema": SCHEMA, "status": self.status, "request": self.request,
                               "refusal": self.refusal, "notes": list(self.notes)}
        out["analysis_progress"] = self.progress.payload()
        out["source_coverage"] = source_coverage(self)
        if self.stop_after in ('structure', 'selection', 'workload', 'dependency', 'execution-structure', 'pipeline-analysis', 'region-layout', 'region-segments', 'region-composition'):
            out['analysis_scope'] = self.stop_after
            out['passes'] = fact(self.stage_results)
            reason = 'requested_stage_stop' if self.structure_report is not None and self.status == 'complete' else 'upstream_not_completed'
            for stage in ('entry', 'capture', 'structure', 'selection', 'execution-structure', 'pipeline-analysis', 'region-layout', 'region-segments', 'region-composition', 'workload', 'aggregation', 'semantics', 'dependencies', 'program', 'analysis'):
                out['passes'].setdefault(stage, {'execution_status': 'not_run', 'reason': reason})
            out['structure'] = fact(self.structure_report)
            if self.selection_report is not None:
                out['selection'] = fact(self.selection_report)
            if self.stop_after == 'workload':
                out['workload'] = fact(self.workload_report)
            if self.stop_after == 'dependency':
                out['dependency'] = fact(self.dependency_report)
            if self.stop_after in ('execution-structure', 'pipeline-analysis', 'region-layout', 'region-segments', 'region-composition'):
                out['execution_structure'] = fact(self.execution_structure_report)
            if self.stop_after in ('pipeline-analysis', 'region-layout', 'region-segments', 'region-composition'):
                out['pipeline_analysis'] = fact(self.pipeline_analysis_report)
            if self.stop_after in ('region-layout', 'region-segments', 'region-composition'):
                out['region_layout'] = fact(self.region_layout_report)
            if self.stop_after in ('region-segments', 'region-composition'):
                out['region_segments'] = fact(self.region_segments_report)
            if self.stop_after == 'region-composition':
                out['region_composition'] = fact(self.region_composition_report)
        if self.capture is not None:
            device = self.capture.device
            out["identity"] = {
                "planned_ir_sha256": self.capture.planned_sha256,
                "execution_input": self.execution_input,
                "kernel_source_sha256": hashlib.sha256(self.capture.kernel_source.encode()).hexdigest(),
                "compiler": dict(self.capture.compiler),
                "pass_configs": {k: v for k, v in self.capture.pass_configs},
                "target_arch": self.capture.target_arch,
                "tilesight_revision": None if self.tilesight is None else self.tilesight.revision,
                "arch": self.arch_name, "arch_profile": self.arch_profile, "context": self.context,
            }
            out["prediction_scope"] = dict(self.capture.selection)
            out["launch"] = {"symbol": device.symbol, "threads": device.thread_count,
                             "dynamic_shared_bytes": device.dynamic_shared_bytes,
                             "mechanisms": list(device.mechanisms)}
        if self.program is not None:
            out["launch"].update({"grid": dict(self.program.grid), "warp_specialized": self.program.warp_specialized,
                                  "roles": list(self.program.actors), "bindings": dict(self.program.bindings)})
            out["program"] = _program_payload(self.program)
        if self.residency is not None:
            r = self.residency
            out["residency"] = {"ctas_per_sm": r.resident_ctas_per_sm, "source": "TileSight declared storage",
                                "max_blocks_per_sm": r.max_blocks_per_sm, "binding": list(r.binding),
                                "storage_per_cta_bytes": dict(r.storage_per_cta),
                                "capacity_per_sm_bytes": dict(r.capacity_per_sm),
                                "unchecked_register_buffers": list(r.unchecked_registers)}
        if self.emitted is not None:
            out["emission"] = emitted_payload(self.emitted)
        if self.estimate is not None:
            out.update(_analysis_payload(self))
        if self.observation is not None:
            out["observation"] = dict(self.observation)
            if self.estimate is not None:
                out["observation"]["comparison"] = _comparison(self, out)
        return out


def _comparison(profile: "Profile", payload: Dict[str, Any]) -> List[Dict[str, Any]]:
    facts = profile.observation["measured"]
    traffic = payload["traffic"]
    declared = dict(profile.residency.storage_per_cta) if profile.residency else {}
    threads = profile.capture.device.thread_count
    utilization = next((d["values"].get("kernel_utilization", {}) for d in payload["diagnoses"]
                        if d["kind"] == "pipeline_bottleneck"), {})
    rows = [
        ("kernel time (s)", profile.estimate.kernel_body_s, facts["kernel_time_s"]),
        ("DRAM read (bytes)", traffic["ddr_read_bytes"], facts["dram_read_bytes"]),
        ("DRAM write (bytes)", traffic["ddr_write_bytes"], facts["dram_write_bytes"]),
        ("L2 read (bytes)", traffic["l2_read_request_bytes"], facts["l2_read_bytes"]),
        ("L2 write (bytes)", traffic["l2_write_request_bytes"], facts["l2_write_bytes"]),
        ("resident CTAs per SM", profile.residency.resident_ctas_per_sm if profile.residency else profile.estimate.residency,
         facts["resident_ctas_per_sm"]),
        ("register file per CTA (bytes)", declared.get("register") or None,
         None if facts["registers_per_thread"] is None else facts["registers_per_thread"] * threads * 4),
        ("shared memory per CTA (bytes)", declared.get("smem") or None, facts["smem_per_cta_bytes"]),
        ("tensor pipe busy (%)", 100 * utilization["tensor"] if "tensor" in utilization else None,
         facts["tensor_utilization_pct"]),
    ]
    return [{"quantity": q, "model": m, "measured": v,
             "ratio": None if m is None or v is None or not v else m / v} for q, m, v in rows]


def _program_payload(program: Program) -> Dict[str, Any]:
    from .semantics.accesses import access_payload, participation_payload
    from .semantics.dispatch import dispatch_payload
    def item(x: Any) -> Dict[str, Any]:
        if isinstance(x, LoopN):
            return {"loop": x.name, "trips": x.trips if isinstance(x.trips, int) else str(x.trips), "stages": x.stages,
                    "prologue": [item(y) for y in x.prologue], "body": [item(y) for y in x.body],
                    "epilogue": [item(y) for y in x.epilogue],
                    "issue_order": {k: list(v) for k, v in x.issue_order.items()},
                    "barriers": [list(h) for h in x.hints],
                    "state_dependencies": [{"scope": [s.node_id for s in state.scope],
                                            "storage_id": state.storage_id, "value": state.value,
                                            "reader": state.reader, "writers": list(state.writers),
                                            "relation": state.relation, "first_entry_required": state.first_entry_required,
                                            "iteration_distance": state.iteration_distance, "status": state.status,
                                            "participation": participation_payload(state.participation),
                                            "writer_participation": [participation_payload(d) for d in state.writer_participation]}
                                           for state in x.state_dependencies],
                    "sources": [s.node_id for s in x.sources],
                    "transformation_sources": [s.node_id for s in x.transformation_sources]}
        op: Op = x
        def side(value: Any) -> Any:
            return value if isinstance(value, (str, type(None))) else {"tensor": value.tensor, "items": [list(i) for i in value.items]}
        return {"op": op.name, "kind": op.kind, "role": op.actor, "window": op.window, "src": side(op.src),
                "dst": side(op.dst), "engine": op.engine, "inputs": list(op.inputs), "output": op.output,
                "work_per_element": [list(w) for w in op.ops], "sources": [s.node_id for s in op.sources],
                "accesses": [access_payload(access) for access in op.accesses],
                "call_facts": None if op.call_facts is None else {
                    "name": op.call_facts.name, "arguments": list(op.call_facts.arguments),
                    "resolved_arguments": [str(value) for value in op.call_facts.operands],
                    "annotations": {key: str(value) for key, value in op.call_facts.annotations}},
                "initialization": None if op.initialization is None else {
                    "loop": op.initialization.loop.node_id, "predicate": op.initialization.predicate,
                    "rule": op.initialization.rule}}
    return {
        **({"cta_dispatch": dispatch_payload(program.cta_dispatch)} if program.cta_dispatch is not None else {}),
        "tensors": {n: {"shape": list(t.shape), "dtype": t.dtype, "source": t.source,
                        "view": None if t.view is None else list(t.view)} for n, t in program.tensors.items()},
        "buffers": {n: {"storage": b.storage, "shape": list(b.shape), "dtype": b.dtype, "slots": b.slots,
                        "carried": b.carried} for n, b in program.buffers.items()},
        "items": [item(x) for x in program.items],
        "transformation_sources": [s.node_id for s in program.transformation_sources],
        "call_sites": [{"source": source.node_id, "name": facts.name, "arguments": list(facts.arguments),
                        "resolved_arguments": [str(value) for value in facts.operands],
                        "annotations": {key: str(value) for key, value in facts.annotations}}
                       for source, facts in program.call_sites],
        "effects": [{"call": e.call, "category": e.category, "arguments": list(e.arguments),
                     "resolved_arguments": list(e.resolved_arguments),
                     "loop_sources": [source.node_id for source in e.loop_sources],
                     "source": e.source.node_id if e.source else None, "loops": list(e.loops),
                     "threads": e.threads, "predicate": e.predicate, "treatment": e.treatment,
                     "logical_lanes": [list(lane) for lane in e.logical_lanes], "thread_selection": e.thread_selection}
                    for e in program.effects],
    }


def _traffic(t: Any) -> Dict[str, float]:
    return {k: float(getattr(t, k)) for k in ("payload_read_bytes", "payload_write_bytes", "ddr_read_bytes",
                                                "ddr_write_bytes", "l2_read_request_bytes", "l2_write_request_bytes",
                                                "l1_5_read_request_bytes", "l1_5_write_request_bytes")}


def _analysis_payload(profile: Profile) -> Dict[str, Any]:
    est = profile.estimate
    single = est.single
    launch = single.launches["main"]
    loops = []
    for path in single.regions:
        region = single.regions[path]
        if region.kind != "loop":
            continue
        ii = region.ii
        loops.append({
            "path": path, "trips": region.trip_count, "total_s": region.total_s, "steady_s": region.steady_s,
            "ii": None if ii is None else {k: getattr(ii, k) for k in ("resource_ii_s", "recurrence_ii_s", "credit_ii_s",
                                                                        "selected_ii_s", "scope", "search_complete")},
            "service_per_iteration_s": loop_service(single, path) if ii is not None else {},
        })
    ops = []
    source_by_path = {} if profile.emitted is None else {s.path: source_payload(s) for s in profile.emitted.sources}
    for path in single.ops:
        op = single.ops[path]
        group = op.cost_groups[0] if op.cost_groups else None
        ops.append({"path": path, "kind": op.kind, "count": op.count, "useful_flops": op.useful_flops,
                    "executed_bytes": op.executed_bytes,
                    "latency_s": None if group is None else group.completion_latency_s,
                    "service_s": {} if group is None else {r: s for r, s in group.service_s},
                    "traffic": _traffic(op.traffic_total), "source": source_by_path.get(path)})
    payload = {
        "estimate": {"kernel_body_s": est.kernel_body_s, "upper_s": est.upper_s, "composition": est.composition,
                     "compile_facts_only_s": profile.baseline_s,
                     "resident_ctas_per_sm": est.residency, "effective_resident_ctas_per_sm": est.effective_residency,
                     "single_cta_kernel_body_s": launch.kernel_body_s,
                     "waves_single_cta": launch.waves, "work_units": launch.work_units, "sm_count": launch.sm_count},
        "loops": loops, "ops": ops, "traffic": _traffic(launch.traffic_total),
        "tilesight_notes": list(single.diagnostics.notes) + list(getattr(single.diagnostics, "approximations", ())),
    }
    payload["diagnoses"] = diagnose(profile, payload, profile.observation)
    payload["diagnosis_policy"] = dict(POLICY)
    return payload


def builder(profile: Profile) -> Any:
    """``residency -> tilesight Program`` for this profile's translated kernel."""

    if not model_inputs_available(profile):
        raise ValueError("model analysis requires an actual Program and backend inputs; diagnostics are not executable")
    if profile.emitted is None:
        profile.emitted = emit_program(profile.program, profile.tilesight.sight, residency=1,
                                       mechanisms=profile.capture.device.mechanisms, progress=profile.progress)
    emitted = profile.emitted
    return lambda residency: with_residency(emitted, residency)


def _request(kernel: KernelRequest) -> Dict[str, Any]:
    return {"file": kernel.file, "function": kernel.function, "factory_args": dict(kernel.factory_args),
            "specialization": dict(kernel.specialization), "target_arch": kernel.target_arch,
            "pass_configs": None if kernel.pass_configs is None else dict(kernel.pass_configs),
            "bindings": dict(kernel.bindings)}


def profile_request(kernel: KernelRequest, *, tilesight_source_root: Optional[str] = None,
                    arch: str = "H200_SXM", arch_profile: str = "set_to_microbench",
                    clock_overrides: Optional[Mapping[str, float]] = None,
                    residency_override: Optional[int] = None,
                    prim_func: Any = None, stop_after: Optional[str] = None,
                    pipeline_inner_loop_mode: Optional[str] = None, prepared=None) -> Profile:
    if stop_after not in (None, 'structure', 'selection', 'workload', 'dependency', 'execution-structure', 'pipeline-analysis', 'region-layout', 'region-segments', 'region-composition'):
        raise ValueError('stop_after must be None, structure, selection, workload, dependency, execution-structure, pipeline-analysis, region-layout, region-segments or region-composition')
    if pipeline_inner_loop_mode not in (None, 'full', 'cap16'):
        raise ValueError('pipeline_inner_loop_mode must be full or cap16')
    if pipeline_inner_loop_mode is not None and stop_after not in ('execution-structure', 'pipeline-analysis', 'region-layout', 'region-segments', 'region-composition'):
        raise ValueError('pipeline_inner_loop_mode currently requires stop_after=execution-structure, pipeline-analysis, region-layout, region-segments or region-composition')
    profile = Profile("refused", _request(kernel), arch_name=arch, arch_profile=arch_profile)
    if stop_after in ('execution-structure', 'pipeline-analysis', 'region-layout', 'region-segments', 'region-composition'):
        profile.request['pipeline_inner_loop_mode'] = pipeline_inner_loop_mode or 'cap16'
    profile.stop_after = stop_after
    stage_started = time.perf_counter()
    def enter(stage):
        nonlocal stage_started
        if stop_after:
            previous = profile.progress.stage
            if previous in profile.stage_results:
                profile.stage_results[previous].update(execution_status='completed',
                    elapsed_seconds=time.perf_counter() - stage_started)
            profile.stage_results[stage] = {'execution_status': 'running'}
        profile.progress.enter(stage)
        stage_started = time.perf_counter()
    try:
        enter('entry')
        from .runtime.preparation import obtain_prepared
        def prepare_stage(name, fn):
            enter(name)
            return fn()
        prepared = obtain_prepared(kernel, prepared=prepared, prim_func=prim_func, run=prepare_stage)
        kernel = prepared.request
        profile.capture = prepared.captured
        profile.execution_input = prepared.execution_input
        profile.notes.append("pass configs from %s" % prepared.pass_configs_source)
        bindings = dict(kernel.bindings)
        if stop_after in ('structure', 'selection', 'workload', 'dependency', 'execution-structure', 'pipeline-analysis', 'region-layout', 'region-segments', 'region-composition'):
            from .semantics.context import input_context
            from .semantics.structure import extract_structure
            from .semantics.structure_pass import normalize_structure, structure_report, syntax_report, STRUCTURE_SCHEMA_VERSION
            enter('structure')
            tree = extract_structure(profile.capture.planned.body)
            profile.structure_report = {'schema_version': STRUCTURE_SCHEMA_VERSION, 'raw_tree': syntax_report(tree),
                'summary': {'stage': 'structure', 'execution_status': 'running', 'coverage_status': 'unknown'}}
            context, records, issues = input_context(profile.capture.planned, bindings, require_complete=False)
            result = normalize_structure(tree, context, compiler_layout_facts=profile.capture.shared_layout_facts)
            artifact = structure_report(result)
            artifact['input_bindings'] = dict(records)
            artifact['input_issues'] = [dict(code=code, message=message) for code, message in issues]
            if issues:
                artifact['summary']['coverage_status'] = 'limited'
            profile.structure_report = artifact
            profile.stage_results['structure'].update(execution_status='completed',
                coverage_status=artifact['summary']['coverage_status'],
                elapsed_seconds=time.perf_counter() - stage_started)
            if stop_after != 'structure':
                enter('selection')
                from .semantics.branch_selection import select_branches, branch_selection_report
                result = select_branches(result)
                selected = branch_selection_report(result)
                selected['input_issues'] = artifact['input_issues']
                selected['input_bindings'] = artifact['input_bindings']
                if issues:
                    selected['summary']['coverage_status'] = 'limited'
                profile.selection_report = selected
                profile.stage_results['selection'].update(execution_status='completed',
                    coverage_status=selected['summary']['coverage_status'],
                    elapsed_seconds=time.perf_counter() - stage_started)
            if stop_after in ('execution-structure', 'pipeline-analysis', 'region-layout', 'region-segments', 'region-composition'):
                enter('execution-structure')
                from .semantics.scheduling_plan import normalize_execution_structure, execution_structure_report
                execution = normalize_execution_structure(result, inner_loop_mode=pipeline_inner_loop_mode or 'cap16')
                profile.execution_structure_report = execution_structure_report(execution)
                profile.execution_structure_report['inherited_context']['input_issues'] = artifact['input_issues']
                profile.execution_structure_report['inherited_context']['input_bindings'] = artifact['input_bindings']
                if issues:
                    profile.execution_structure_report['summary']['coverage_status'] = 'limited'
                profile.stage_results['execution-structure'].update(execution_status='completed',
                    coverage_status=profile.execution_structure_report['summary']['coverage_status'],
                    elapsed_seconds=time.perf_counter() - stage_started)
            if stop_after in ('pipeline-analysis', 'region-layout', 'region-segments', 'region-composition'):
                enter('pipeline-analysis')
                from .semantics.scheduling_plan import analyze_pipeline_scopes, pipeline_analysis_report
                pipeline_result = analyze_pipeline_scopes(execution)
                profile.pipeline_analysis_report = pipeline_analysis_report(pipeline_result)
                profile.pipeline_analysis_report['inherited_context']['input_issues'] = artifact['input_issues']
                profile.pipeline_analysis_report['inherited_context']['input_bindings'] = artifact['input_bindings']
                from .semantics.workload import extract_operation_work
                from .semantics.workload.binding import bind_source_work
                from .semantics.ws_projection.stage import project_ws_pipeline
                ws_work = bind_source_work(result, extract_operation_work(result))
                ws_stage = project_ws_pipeline(ws_work, execution, pipeline_result)
                pipeline_result = ws_stage.analysis
                profile.pipeline_analysis_report['ws_projection'] = tuple(
                    projection.report for projection in ws_stage.timings)
                from .semantics.scheduling_plan.pipeline_output import assemble_pipeline_output, pipeline_output_report
                output = assemble_pipeline_output(pipeline_result, ws_stage.timings)
                profile.pipeline_analysis_report['output'] = pipeline_output_report(output)
                profile.stage_results['pipeline-analysis'].update(execution_status='completed',
                    coverage_status=profile.pipeline_analysis_report['summary']['coverage_status'],
                    relation_analysis=profile.pipeline_analysis_report['summary']['relation_analysis'],
                    elapsed_seconds=time.perf_counter() - stage_started)
            if stop_after in ('region-layout', 'region-segments', 'region-composition'):
                enter('region-layout')
                from .semantics.scheduling_plan.composition import reduce_regions, reduction_report
                region_layout = reduce_regions(output)
                profile.region_layout_report = reduction_report(region_layout)
                profile.region_layout_report['inherited_context'].update(
                    **profile.pipeline_analysis_report['inherited_context'],
                    p2_summary=profile.pipeline_analysis_report['summary'])
                profile.region_layout_report['inherited_context'].update(
                    input_issues=artifact['input_issues'], input_bindings=artifact['input_bindings'],
                    structure_summary=artifact['summary'], selection_summary=selected['summary'])
                profile.stage_results['region-layout'].update(execution_status='completed',
                    coverage_status=profile.region_layout_report['summary']['coverage_status'],
                    elapsed_seconds=time.perf_counter() - stage_started)
            if stop_after in ('region-segments', 'region-composition'):
                enter('region-segments')
                from .semantics.scheduling_plan.composition.chains import analyze_chains, chain_analysis_report
                segment_result = analyze_chains(region_layout)
                profile.region_segments_report = chain_analysis_report(segment_result)
                profile.region_segments_report['inherited_context'].update(**profile.region_layout_report['inherited_context'])
                profile.stage_results['region-segments'].update(execution_status='completed',
                    coverage_status=profile.region_segments_report['summary']['coverage_status'],
                    elapsed_seconds=time.perf_counter() - stage_started)
            if stop_after == 'region-composition':
                enter('region-composition')
                from .semantics.scheduling_plan.composition.assembly import assemble_chains, composition_report
                profile.region_composition_report = composition_report(assemble_chains(region_layout, segment_result))
                profile.region_composition_report['inherited_context'].update(**profile.region_layout_report['inherited_context'])
                profile.stage_results['region-composition'].update(execution_status='completed',
                    coverage_status=profile.region_composition_report['summary']['coverage_status'],
                    elapsed_seconds=time.perf_counter() - stage_started)
            if stop_after == 'workload':
                enter('workload')
                from .semantics.workload import extract_operation_work, operation_work_report
                from .semantics.workload.binding import bind_source_work, source_work_report
                local_work = extract_operation_work(result)
                profile.workload_report = operation_work_report(local_work)
                profile.workload_report['source_binding'] = source_work_report(bind_source_work(result, local_work))
                profile.workload_report['inherited_context'] = {
                    'selection_summary': selected['summary'],
                    'selections': selected['selections'],
                    'selected_structure_issues': selected['summary'].get('issues', []),
                    'structure_coverage_status': artifact['summary']['coverage_status'],
                    'structure_issues': artifact['summary'].get('issues', []),
                    'missing_sources': artifact['summary'].get('missing_sources', []),
                    'input_issues': artifact['input_issues']}
                profile.stage_results['workload'].update(execution_status='completed',
                    coverage_status=profile.workload_report['summary']['coverage_status'],
                    elapsed_seconds=time.perf_counter() - stage_started)
            if stop_after == 'dependency':
                enter('dependencies')
                from .semantics.dependency_pass import analyze_dependencies, dependency_report
                profile.dependency_report = dependency_report(analyze_dependencies(result))
                profile.dependency_report['inherited_context'] = {
                    'selection_summary': selected['summary'],
                    'selections': selected['selections'],
                    'selected_structure_issues': selected['summary'].get('issues', []),
                    'structure_coverage_status': artifact['summary']['coverage_status'],
                    'structure_issues': artifact['summary'].get('issues', []),
                    'missing_sources': artifact['summary'].get('missing_sources', []),
                    'input_issues': artifact['input_issues']}
                profile.stage_results['dependencies'].update(execution_status='completed',
                    coverage_status=profile.dependency_report['summary']['coverage_status'],
                    relation_analysis=profile.dependency_report['relation_analysis'],
                    elapsed_seconds=time.perf_counter() - stage_started)
            profile.status = 'complete'
            profile.progress.enter(stop_after + '_complete')
            return profile
        profile.program = translate(profile.capture, bindings, progress=profile.progress)
        if profile.program is None:
            profile.status = 'partial'
            return profile
        profile.notes.extend(profile.program.notes)
        profile.progress.enter("backend_loading")
        ts = backend.load(tilesight_source_root)
        profile.tilesight = ts
        arch_obj = backend.arch(ts, arch, arch_profile)
        target = builder(profile)(1)
        profile.progress.enter("residency")
        profile.residency = solve_residency(target, arch_obj, backend.options(ts))
        profile.notes.extend(profile.residency.notes)
        residency = residency_override or profile.residency.resident_ctas_per_sm
        context = None
        if clock_overrides:
            context = ts.sight.Context(clock_overrides=tuple(sorted(clock_overrides.items())), label="calibrated")
            profile.context = {"clock_overrides": dict(clock_overrides)}
        profile.progress.enter("backend_analysis")
        profile.estimate = backend.estimate(ts, builder(profile), arch_obj, residency, context=context)
        profile.status = "complete"
        profile.progress.enter("complete")
    except Refusal as refusal:
        profile.refusal = refusal.payload()
        profile.progress.interrupt(profile.refusal)
        if profile.progress.structure and profile.progress.stage in SEMANTIC_STAGES:
            profile.status = "partial"
    except Exception as error:  # a TileSight contract violation is a refusal of this program, with the reason
        name = type(error).__name__
        if stop_after:
            profile.status = 'failed'
            profile.refusal = {'code': profile.progress.stage.upper() + '_STAGE_ERROR', 'type': name, 'message': str(error)}
            profile.progress.interrupt(profile.refusal)
        elif name in ("ContractError", "UnsupportedError", "ModelingValidationError", "LoweringError"):
            profile.refusal = {"code": "TILESIGHT_" + name.upper(), "message": str(error)}
            profile.progress.interrupt(profile.refusal)
            if profile.progress.structure and profile.progress.stage in SEMANTIC_STAGES:
                profile.status = "partial"
        else:
            raise
    if stop_after:
        profile.stage_results.setdefault(profile.progress.stage, {}).update(
            execution_status='failed', elapsed_seconds=time.perf_counter() - stage_started,
            problem=profile.refusal)
        if profile.structure_report is not None and profile.progress.stage == 'structure':
            profile.structure_report['summary']['execution_status'] = 'failed'
    return profile


def profile_source_file(file: str, function: str = "build_kernel", *, factory_args: Optional[Mapping[str, Any]] = None,
                        specialization: Optional[Mapping[str, Any]] = None, target_arch: str = "sm_90a",
                        pass_configs: Optional[Mapping[str, Any]] = None, bindings: Optional[Mapping[str, int]] = None,
                        prim_func_name: Optional[str] = None, device_kernel: Optional[str] = None, compile_flags=None, **options: Any) -> Profile:
    kernel = KernelRequest(str(file), function, dict(factory_args or {}), dict(specialization or {}), target_arch,
                           None if pass_configs is None else dict(pass_configs), dict(bindings or {}), prim_func_name, device_kernel, compile_flags)
    return profile_request(kernel, **options)


def profile_primfunc(prim_func: Any, *, target_arch: str = "sm_90a", pass_configs: Optional[Mapping[str, Any]] = None,
                     bindings: Optional[Mapping[str, int]] = None, name: str = "primfunc", device_kernel: Optional[str] = None, compile_flags=None, **options: Any) -> Profile:
    kernel = KernelRequest(name, "<primfunc>", {}, {}, target_arch, dict(pass_configs or {}), dict(bindings or {}), device_kernel=device_kernel, compile_flags=compile_flags)
    return profile_request(kernel, prim_func=prim_func, **options)


def dumps(profile: Profile) -> str:
    return json.dumps(profile.payload(), indent=1, sort_keys=True, default=str)
