"""P3 local protocol interpretation. Queues are not inferred from adjacency."""
from math import prod

from ...participant_domains import integer
from ..conservative.contracts import IssueRelation
from ..conservative.policy import decide_dependency


def protocol(item):
    site = item.operation.site
    name = site.name
    args = tuple(getattr(site.expression, 'args', ()))
    attrs = getattr(site.expression, 'annotations', None) or {}
    if name == 'tl.tileop.async_copy':
        return ('implicit_copy' if integer(attrs.get('no_implicit_async_commit_wait', 0)) == 0
                else 'unknown_async_copy'), args
    if name in ('tirx.ptx_commit_group', 'tl.cp_async_commit'):
        return 'commit', args
    if name in ('tirx.ptx_wait_group', 'tl.cp_async_wait'):
        return 'wait', args
    if name == 'tirx.tvm_storage_sync':
        return 'rendezvous', args
    if any(s in name for s in ('mbarrier', 'barrier_noinc', 'wgmma', 'bulk_', 'tma_', 'fence', 'warpgroup')):
        return 'unsupported_protocol', args
    return 'ordinary', args


def apply_protocol(item, state, records, *, unordered=False):
    identity, domain = item.endpoint_id, item.domain
    kind, args = protocol(item)
    key = (domain.frame, domain.box.bounds) if domain.box is not None and domain.definite else None
    if kind == 'ordinary':
        return False
    records.append((identity, kind, tuple(str(a) for a in args)))
    if kind == 'implicit_copy':
        # The registered high-level operation includes its own commit/wait.
        state.assumptions.append((identity, 'implicit_copy_completion_event'))
        return True
    if kind in ('unsupported_protocol', 'unknown_async_copy') or unordered or key is None:
        state.pending.append((identity, kind, 'transfer_unresolved'))
        state.diagnostics.append((identity, 'protocol_transfer_unresolved'))
        return True
    if kind in ('commit', 'wait'):
        # Explicit submits are not fabricated from a pipeline-intent annotation.
        state.pending.append((identity, 'cp_async', kind, key, tuple(str(a) for a in args)))
        state.diagnostics.append((identity, 'async_submission_or_entry_state_required'))
        return True
    shared = getattr(args[0], 'value', args[0]) if args else None
    count = integer(args[2]) if len(args) == 3 else None
    valid = shared in ('shared', 'shared.dyn') and (
        len(args) == 1 and domain.full_cta or len(args) == 3 and integer(args[1]) is not None
        and integer(args[1]) >= 0 and count == prod(hi - lo for lo, hi in domain.box.bounds))
    if not valid:
        state.pending.append((identity, 'rendezvous', 'participant_count_or_identity_unresolved'))
        state.diagnostics.append((identity, 'rendezvous_participants_unresolved'))
        return True
    # Completion constraints use only ordinary memory already encountered.
    # No fence or CTA barrier is treated as an async drain.
    for source, source_domain in state.ordinary_memory:
        decision = decide_dependency(IssueRelation(source_domain, domain))
        if decision.disposition == 'emit':
            state.add(source, identity, 'synchronization', conservative=True,
                      reason='ordinary memory before rendezvous; no asynchronous drain')
    state.releases.append((identity, domain))
    state.pending.append((identity, 'rendezvous_boundary', key))
    return True
