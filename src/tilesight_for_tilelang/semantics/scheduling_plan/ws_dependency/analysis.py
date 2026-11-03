"""Stage orchestration; consumes only WSPreparedScope."""
from .contracts import WSDependencyPlan
from dataclasses import replace
from .rounds import register
from .edges import EdgeTable
from .roles import analyze_role_issue
from .events import partition_events
from ..ws.contracts import WSPreparedScope
from .barriers import solve as solve_protocols
from .wgmma import solve as solve_wgmma
from .closure import close
from .memory import analyze as analyze_memory
from .incoming import execution_view
from .cp_async import solve as solve_cp_async


def analyze_ws_scope(prepared_scope):
    if not isinstance(prepared_scope, WSPreparedScope):
        raise TypeError('WS dependency analysis requires a P1 WSPreparedScope')
    normalization = prepared_scope.persistent_normalization
    if normalization is not None and normalization.status == 'prepared':
        prepared_scope = normalization.scope
    solver_scope = execution_view(prepared_scope)
    rounds, endpoints, findings = register(solver_scope)
    if normalization is not None and normalization.status != 'prepared':
        findings += ((prepared_scope.scope_id, 'persistent_task_preparation_pending'),)
    incoming_ids = {o.instance_id for o in prepared_scope.incoming_operations}
    endpoints = tuple(replace(e, work_ownership='external_reference')
                      if e.endpoint_id in incoming_ids else e for e in endpoints)
    events, partition_findings = partition_events(endpoints, solver_scope.protocol_inputs)
    table = EdgeTable(events)
    findings += partition_findings
    closures=[]
    findings += analyze_role_issue(solver_scope, events, table, closures)
    data_relations, data_findings, assumptions = analyze_memory(events,{r.loop_ref:r for r in rounds},table)
    assumptions = list(assumptions)
    relations, boundaries = table.snapshot()
    barrier_result = solve_protocols(solver_scope, events, {r.loop_ref:r for r in rounds})
    protocol_relations, protocol_findings = barrier_result.relations, barrier_result.findings
    wgmma_relations, wgmma_findings = solve_wgmma(solver_scope, events, {r.loop_ref:r for r in rounds})
    protocol_relations += wgmma_relations
    protocol_findings += wgmma_findings
    cp_relations, cp_findings, cp_assumptions = solve_cp_async(events, {r.loop_ref:r for r in rounds})
    protocol_relations += cp_relations
    protocol_findings += cp_findings
    assumptions.extend(cp_assumptions)
    closure_relations, closure_findings = close(
        closures,events,{r.loop_ref:r for r in rounds},assumptions)
    protocol_relations += closure_relations
    protocol_relations += data_relations
    result = WSDependencyPlan(prepared_scope.scope_id, prepared_scope, rounds,
                            endpoints, relations, boundaries, findings + protocol_findings + closure_findings + data_findings,
                            events=events, protocol_relations=protocol_relations,
                            flips=barrier_result.flips, initial_satisfactions=barrier_result.initial,
                            protocol_actions=barrier_result.actions, barrier_result=barrier_result,
                            persistent_normalization=normalization,
                            assumptions=tuple(assumptions))
    result = replace(result, stages=tuple((name,
        ('partial' if protocol_findings else 'completed') if name=='barrier_generations' else
        ('partial' if data_findings else 'completed') if name=='local_data' else
        ('partial' if closure_findings else 'completed') if name=='round_issue_closure' else status)
        for name,status in result.stages))
    if findings:
        result = replace(result, stages=tuple((name, 'partial' if name == 'role_issue' else status)
                                             for name, status in result.stages))
    if not result.diagnostics and not prepared_scope.diagnostics:
        result=replace(result,backend_readiness='ready_for_ws_projection')
    from .export_domains import export_event_domains
    result=replace(result,event_domains=export_event_domains(events,{r.loop_ref:r for r in rounds}))
    return result
