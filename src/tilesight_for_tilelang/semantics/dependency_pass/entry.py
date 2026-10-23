"""Inventory the structure result without running the old dependency engine."""
import json
from dataclasses import replace

from ..issuers import context_reference
from .contracts import DependencyEndpoint, DependencyIssue, DependencyResult
from .accesses import project_accesses, unresolved_fields


def operation_id(site):
    return 'operation:' + json.dumps([site.source.path, site.occurrence, site.expression_path],
                                     separators=(',', ':'), ensure_ascii=True)


def analyze_dependencies(structure, *, infer=True):
    nodes = {}
    def visit(node):
        key = (node.source.path, node.occurrence)
        if key in nodes:
            raise ValueError('duplicate contextual structure identity')
        nodes[key] = node
        for _, child in node.children:
            visit(child)
    visit(structure.normalized_root)
    bindings = {(b.source.path, b.occurrence): b for b in structure.issuers.bindings} if structure.issuers else {}
    endpoints, issues = [], []
    for site in structure.operation_sites:
        key = (site.source.path, site.occurrence)
        node = nodes[key]  # Broken inventory contracts are execution failures, not semantic gaps.
        binding = bindings.get(key)
        identity = operation_id(site)
        access_refs = tuple(identity + ':access:' + json.dumps([a.operand, i], separators=(',', ':'))
                            for i, a in enumerate(site.accesses))
        endpoints.append(DependencyEndpoint(identity, site, node, context_reference(site.occurrence),
            binding.issuer_ref if binding else None, binding.status if binding else 'not_analyzed', access_refs))
        for access_ref, access in zip(access_refs, site.accesses):
            for reason in access.diagnostics:
                issues.append(DependencyIssue(reason, access_ref, (identity,),
                    'Unresolved source access description; dependency interpretation has not run.'))
    projection = project_accesses(structure, endpoints)
    for access, name, reason in unresolved_fields(projection):
        issues.append(DependencyIssue(reason, access.access_ref + ':' + name, (access.endpoint_id,),
            'Access expression retained without a resolved value; no independence or numeric address is inferred.'))
    result = DependencyResult(structure, tuple(endpoints), issues=tuple(issues), access_projection=projection)
    if infer and structure.queries is not None:
        from .scalars import scalar_overlay
        endpoints, scalar_accesses, scalar_issues = scalar_overlay(structure, result.endpoints, operation_id)
        result = replace(result, endpoints=endpoints, scalar_accesses=scalar_accesses,
                         issues=(*result.issues, *scalar_issues))
        from .ordinary import analyze_ordinary
        ordinary, relations, findings = analyze_ordinary(structure, result.endpoints, projection, scalar_accesses)
        completed = ordinary['execution_status'] == 'completed'
        result = replace(result, ordinary=ordinary, relations=relations, issues=(*result.issues, *findings),
            relation_status='completed' if completed else 'not_run',
            relation_reason='' if completed else ordinary['routing']['status'])
    return result
