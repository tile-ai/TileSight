"""Per-generation TMA byte balance, independent of averaged workload."""
from math import lcm, prod
from ..facts import integer
from .normalize import Pending
from .series import last


def amount(facts, event, record):
    action = record['action']
    count = (event.participants.value or {}).get('count')
    issuers = integer(count.value) if count and count.state == 'known' else None
    if action in ('expect_tx', 'arrive_expect_tx'):
        value = record.get('parameters', {}).get('arg:1', {}).get('value')
        n = integer(value.value) if value and value.state == 'known' else None
        if n is None or n < 0 or issuers is None:
            raise Pending('ws_transaction_expected_bytes_unresolved')
        return n * issuers
    transaction = record.get('transaction') or {}
    extents = [integer(x) for x in transaction.get('extents', ())]
    dtype = transaction.get('element_dtype')
    if not extents or any(x is None or x < 0 for x in extents) or not dtype:
        raise Pending('ws_transaction_bytes_unresolved')
    dt = facts.q.tvm.DataType(dtype)
    bits = int(dt.bits) * int(dt.lanes)
    if bits % 8:
        raise Pending('ws_transaction_bytes_unresolved')
    # A tile call denotes one transfer. A lowered instruction is issued by
    # each elected lane; these are different semantic granularities.
    op = facts.m.operations[event.operation_ref]
    if op.semantics['opcode'] == 'tl.tileop.tma_copy':
        issuers = 1
    if issuers is None:
        raise Pending('ws_transaction_issuer_count_unresolved')
    return prod(extents) * (bits // 8) * issuers


def balance(facts, events, records, expected, completed, budget=256):
    """Prove equality on every generation, never just equal grand totals."""
    rows = [(rank, sign * amount(facts, events[row['event_ref']], records[row['event_ref']]))
            for sign, pairs in ((1, expected), (-1, completed)) for row, rank in pairs]
    if not rows:
        return
    cuts = sorted({x for rank, _ in rows for x in (rank['first'], last(rank) + 1)})
    work = 0
    for lo, hi in zip(cuts, cuts[1:]):
        active = [(r, w) for r, w in rows if r['first'] <= lo <= last(r)]
        period = lcm(*(r['step'] for r, _ in active))
        n = min(period, hi - lo)
        work += n
        if work > budget:
            raise Pending('ws_transaction_balance_proof_budget')
        for generation in range(lo, lo + n):
            if sum(w for r, w in active if (generation-r['first']) % r['step'] == 0):
                raise Pending('ws_transaction_byte_mismatch')
