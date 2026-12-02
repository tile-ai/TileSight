"""Optional NVCC cost inference over sealed S6 facts; never changes execution.

v1 uses statement-local pure CSE, FP32 mul/add contraction and a 32-bit
AND/XOR LOP3 pattern. It does not remove loads or infer cross-loop reuse.
"""
from collections import Counter, defaultdict
from dataclasses import dataclass, field, replace
from .evidence import digest

VERSION = 'nvcc-cost/v1'


@dataclass
class CompilerCostPlan:
    enabled: bool
    configuration: dict
    changes: dict = field(default_factory=dict)
    skipped: dict = field(default_factory=dict)

    def report(self):
        return dict(version=VERSION, enabled=self.enabled, configuration=self.configuration,
                    changes=self.changes, skipped=self.skipped,
                    scope='statement_local_cost_only; S6 dependencies retained')


def infer(plan, *, enabled=True, target_arch='sm_90a', compile_flags=None):
    if type(enabled) is not bool:
        raise TypeError('infer_nvcc must be a bool')
    flags = tuple(compile_flags or ())
    result = CompilerCostPlan(enabled, dict(target_arch=target_arch, compile_flags=flags,
        evidence_profile='CUDA12.9/sm_90a/O3', compiler_version_verified=False))
    if not enabled:
        return result
    # This initial rule set is backed by the pinned Hopper compilation audit.
    if target_arch != 'sm_90a':
        result.skipped['configuration'] = 'target_not_validated'
        return result
    no_optimization = any(f in ('-G', '--device-debug', '-O0', '--optimize=0') for f in flags)
    no_optimization |= any(f in ('-O', '--optimize') and i + 1 < len(flags) and flags[i + 1] == '0'
                           for i, f in enumerate(flags))
    if no_optimization:
        result.skipped['configuration'] = 'optimization_disabled'
        return result
    fmad = not any('fmad' in f for f in flags)  # explicit options parsed below
    for i, f in enumerate(flags):
        if f.startswith(('--fmad=', '-fmad=')):
            fmad = f.split('=', 1)[1].lower() == 'true'
        elif f in ('--fmad', '-fmad') and i + 1 < len(flags):
            fmad = flags[i + 1].lower() == 'true'
    buckets = defaultdict(list)
    uses = Counter()
    for eid, rid in plan.model.layout.event_regions.items():
        record = plan.model.event_facts[eid]
        source = plan.model.operations[record.operation_ref]
        evidence = source.compiler_evidence
        if evidence:
            uses.update((rid, evidence['statement'], child) for _, child in evidence['inputs'])
        if not evidence or record.issues or source.work['disposition'] == 'dependency_only':
            continue
        event = plan.regions[rid].events[eid]
        if event.work_allocation.get('work_owner') is False:
            continue
        amounts = tuple((q['metric'], q['unit'], value) for q, value in record.quantities)
        domain = digest((rid, evidence['statement'], event.participants, event.guards,
                         event.bindings, event.inner_iterations, amounts,
                         record.normalization))
        buckets[(rid, evidence['statement'], domain)].append((eid, evidence))
    for (rid, statement, _), rows in buckets.items():
        groups = defaultdict(list)
        for eid, e in rows:
            groups[e['expression']].append((eid, e))
        # Sharing an issue budget avoids inventing a new producer/dependency.
        for key, members in groups.items():
            # Multiple executions of one syntax occurrence are not CSE, even
            # when a compressed S6 model gives them equal coordinates/counts.
            occurrences = {e['result_ref'] for _, e in members}
            if len(members) > 1 and len(occurrences) == len(members):
                for eid, _ in members:
                    result.changes[eid] = dict(scale=1. / len(members),
                        rules=['same_statement_pure_cse'], group=key)
        for key, members in groups.items():
            e = members[0][1]
            if len(members) != 1:
                continue
            for _, child in e['inputs']:
                candidates = groups.get(child, ())
                if len(candidates) != 1 or uses[rid, statement, child] != 1:
                    continue
                cid, ce = candidates[0]
                rule = None
                if fmad and e['opcode'] == 'Add' and ce['opcode'] == 'Mul' and e['dtype'] == ce['dtype'] == 'float32':
                    rule = 'fp32_mul_add_contraction'
                elif e['opcode'] in ('tirx.bitwise_xor', 'tir.bitwise_xor') and ce['opcode'] in ('tirx.bitwise_and', 'tir.bitwise_and') and e['dtype'] == ce['dtype'] and e['dtype'] in ('int32', 'uint32'):
                    rule = 'bit32_and_xor_lop3'
                if rule:
                    # Keep the consumer's one-issue cost, zero only the producer
                    # cost. Semantic workload and all graph nodes remain intact.
                    result.changes[cid] = dict(scale=0., rules=[rule], group=key)
                    break
    return result


def apply(operation, plan):
    """S7 mechanical cost consumption; semantic quantities stay in the ledger."""
    change = plan.changes.get(operation.instance_id)
    if change is None or operation.family != 'scalar':
        return operation
    quantities = tuple(replace(q, value=q.value * change['scale'])
                       if q.metric == 'operation_count' and q.value is not None else q
                       for q in operation.quantities)
    return replace(operation, quantities=quantities)
