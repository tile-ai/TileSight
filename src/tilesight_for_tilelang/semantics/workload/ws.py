"""Workload ownership projections from selected WS facts; no role inference."""
from ..structure_pass import walk_structure
from ..ws_structure.reporting import ws_report


def ownership(structure):
    scopes = tuple(n.ws for n in walk_structure(structure.normalized_root) if getattr(n, 'ws', None))
    owners = {}
    for scope in scopes:
        for role in scope.roles:
            for ref in role.operation_refs:
                if ref in owners:
                    raise ValueError('duplicate WS workload owner')
                owners[ref] = (scope, role)
        for ref in scope.common_operation_refs:
            if ref in owners:
                raise ValueError('duplicate WS workload owner')
            owners[ref] = (scope, None)
    return scopes, owners
def scope_reports(scopes, rows):
    result = []
    for scope in scopes:
        report = ws_report(scope)
        local = [r for r in rows if r.ws_ref == scope.scope_id]
        report['workload_basis'] = 'per_invocation; no temporal or alternative sum'
        report['workload_refs'] = [r.source_id for r in local]
        report['inactive_workload_refs'] = [r.source_id for r in local if r.activation == 'inactive']
        report['workload_issues'] = [dict(source_id=r.source_id, issues=list(r.issues)) for r in local if r.issues]
        for role in report['roles']:
            role['workload_refs'] = [r.source_id for r in local if r.role_ref == role['role_id']]
        report['status'] = 'completed_with_diagnostics' if scope.issues or report['workload_issues'] else 'complete'
        result.append(report)
    return tuple(result)
