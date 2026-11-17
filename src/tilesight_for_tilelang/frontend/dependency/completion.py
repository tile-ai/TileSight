"""TileLang 0.1.12 public operation completion, independent of workload.

Sources: language/copy_op.py (copy retains synchronous semantics even with
TMA preference); language/gemm_op.py (ordinary GEMM inserts its wait).
Explicit async/TMA/WGMMA interfaces retain their protocol obligations.
"""


def classify(op):
    semantic = op.semantics
    name = semantic['opcode']
    annotations = semantic.get('annotations')
    if not isinstance(annotations, dict):
        return semantic['completion']
    async_flags = ('no_implicit_async_commit_wait', 'is_async_copy', 'is_tma_copy',
                   'is_wgmma', 'is_tcgen05')
    for flag in async_flags:
        value = annotations.get(flag)
        if value is not None and (type(value).__name__ not in ('IntImm', 'int', 'bool') or int(value) != 0):
            return semantic['completion']
    if name == 'tl.tileop.gemm':
        wait = next((p.resolved_value for p in op.operands if p.operand_id.endswith('/arg:15')), None)
        if wait is None or wait.state != 'known' or type(wait.value).__name__ not in ('IntImm', 'int') or int(wait.value) != 0:
            return semantic['completion']
    if name in ('tl.tileop.copy', 'tl.tileop.gemm', 'tl.tileop.fill', 'tl.tileop.reduce'):
        return 'synchronous'
    return semantic['completion']


def protocol_contract(op, event, facts):
    """Bind completion identity, never solve barrier generations or workload.

    TileLang 0.1.12 copy_op.py and cuda/intrinsics/macro/wgmma_macro_generator.py:
    TMA load completion is a transaction on a named barrier; each tile WGMMA
    emits one commit. Neither protocol implies a CTA rendezvous. The frozen
    S3 resource address and S4 instance bindings supply the slot expression.
    """
    name = op.semantics['opcode']
    if name == 'tl.tileop.wgmma_gemm':
        return dict(mechanism='wgmma_group', action='submit', implicit_commit=True,
                    implicit_wait=False, rule_ref='tilelang-0.1.12/wgmma-tile-commit')
    if name != 'tl.tileop.tma_copy':
        return {}

    def operand(suffix):
        return next((p for p in op.operands if p.operand_id.endswith(suffix)), None)

    def address(p):
        a = p.address.value if p and isinstance(p.address.value, dict) else {}
        return dict(operand_ref=p.operand_id if p else None,
                    expr_ref=p.expr_ref if p else None,
                    storage_ref=a.get('storage_ref'), view_ref=a.get('view_ref'),
                    offsets=tuple(facts.substitute(v, event.bindings) for v in a.get('offsets', ())),
                    extents=tuple(facts.substitute(v, event.bindings) for v in a.get('extents', ())),
                    address_space=a.get('address_space'), element_dtype=a.get('element_dtype'))

    source, destination = address(operand('/arg:0')), address(operand('/arg:1'))
    src, dst = source['address_space'] or '', destination['address_space'] or ''
    load = src == 'global' and dst.startswith('shared')
    store = src.startswith('shared') and dst == 'global'
    resource = address(operand('/annotation/barrier'))
    annotations = {}
    for p in op.operands:
        if '/annotation/' in p.operand_id and p.role != 'resource':
            annotations[p.operand_id.rsplit('/annotation/', 1)[1]] = dict(
                operand_ref=p.operand_id, expr_ref=p.expr_ref, value=p.resolved_value)
    missing = []
    if not (load or store):
        missing.append('transfer_direction')
    if load and (resource['storage_ref'] is None or not resource['offsets']):
        missing.append('barrier_identity')
    return dict(mechanism='mbarrier' if load else 'tma_store_group' if store else 'tma_unknown',
                action='submit', source=source, destination=destination,
                resource=resource if load else None, annotations=annotations,
                transaction=dict(basis='transfer_region', source_operand_ref=source['operand_ref'],
                                 destination_operand_ref=destination['operand_ref'],
                                 # Protocol bytes come from transfer geometry, not averaged S5 cost.
                                 extents=destination['extents'], element_dtype=destination['element_dtype']),
                missing_fields=tuple(missing), rule_ref='tilelang-0.1.12/tma-user-managed-completion')
