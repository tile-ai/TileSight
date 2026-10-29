"""Stage orchestration; consumes only WSPreparedScope."""
from .contracts import WSDependencyPlan
from .rounds import register
from .edges import EdgeTable
from .roles import analyze_role_issue
from ..ws.contracts import WSPreparedScope


def analyze_ws_scope(prepared_scope):
    if not isinstance(prepared_scope, WSPreparedScope):
        raise TypeError('WS dependency analysis requires a P1 WSPreparedScope')
    rounds, endpoints, findings = register(prepared_scope)
    table = EdgeTable(endpoints)
    findings += analyze_role_issue(prepared_scope, endpoints, table)
    relations, boundaries = table.snapshot()
    return WSDependencyPlan(prepared_scope.scope_id, prepared_scope, rounds,
                            endpoints, relations, boundaries, findings)
