"""Stage orchestration; consumes only WSPreparedScope."""
from .contracts import WSDependencyPlan
from dataclasses import replace
from .rounds import register
from .edges import EdgeTable
from .roles import analyze_role_issue
from .events import partition_events
from ..ws.contracts import WSPreparedScope


def analyze_ws_scope(prepared_scope):
    if not isinstance(prepared_scope, WSPreparedScope):
        raise TypeError('WS dependency analysis requires a P1 WSPreparedScope')
    rounds, endpoints, findings = register(prepared_scope)
    events, partition_findings = partition_events(endpoints)
    table = EdgeTable(events)
    findings += partition_findings
    findings += analyze_role_issue(prepared_scope, events, table)
    relations, boundaries = table.snapshot()
    result = WSDependencyPlan(prepared_scope.scope_id, prepared_scope, rounds,
                            endpoints, relations, boundaries, findings, events=events)
    if findings:
        result = replace(result, stages=tuple((name, 'partial' if name == 'role_issue' else status)
                                             for name, status in result.stages))
    return result
