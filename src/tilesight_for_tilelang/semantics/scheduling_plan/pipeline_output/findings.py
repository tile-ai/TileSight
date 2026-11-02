"""Read produced P2 findings without dependency inference."""

def inherited_requirements(plan):
    same, closure = plan.same_round, plan.cross_round
    findings = list(same.diagnostics if same else ((plan.scope_id, 'same_round_not_run'),))
    treatments = list(same.treatments if same else ())
    if same:
        treatments.extend(t for op in same.projection.operations for t in op.treatments)
    if closure:
        findings.extend((*closure.diagnostics, *closure.issue.diagnostics, *closure.synchronization.diagnostics))
        if closure.memory is not None:
            findings.extend(closure.memory.findings)
        if closure.iteration_treatment is not None:
            treatments.append(closure.iteration_treatment)
    else:
        findings.append((plan.scope_id, 'cross_round_not_run'))
    findings.extend((i.instance_id, 'p2_instance_deferred') for i in plan.deferred_instances if i.disposition != 'inactive')
    findings.extend((n.node_id, 'p2_region_deferred') for n in plan.deferred_regions)
    relation_assumptions = tuple(e for e in (*(same.relations if same else ()),
                                           *(closure.relations if closure else ())) if e.decisions)
    return dict(scope_id=plan.scope_id, findings=tuple(findings), treatments=tuple(treatments),
                relation_assumptions=relation_assumptions,
                relation_status=plan.relation_status)
