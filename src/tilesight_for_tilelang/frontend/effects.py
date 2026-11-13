"""S3 write targets; address coordinates are reads, never mutation targets."""
from .semantics import describe


def storage_target(module, ref):
    e = module.expressions[ref]
    if e.storage_ref:
        return e.storage_ref
    if e.symbol_ref:
        return next((s for s, row in module.storages.items()
                     if row['symbol_ref'] == e.symbol_ref), None)
    if e.opcode == 'Cast':
        return storage_target(module, dict(e.children)['value'])
    if e.opcode == 'Call':
        semantic, roles = describe(e.raw)
        if semantic['kind'] == 'address':
            children = dict(e.children)
            for pos, role in roles.items():
                child = children.get('arg:' + str(pos))
                if role == 'address' and child:
                    return storage_target(module, child)
    return None


def writes(module, op, opaque_targets=None):
    """Return targets and whether their identity is unknown (not their value)."""
    if op.semantics.get('memory_effects_unresolved'):
        return set(module.storages), True
    if op.semantics['kind'] == 'unknown':
        return set(module.storages) if opaque_targets is None else set(opaque_targets), True
    targets = set()
    for pos, effect in op.semantics['effects']:
        if effect not in ('write', 'read_write'):
            continue
        if pos == 'address' and op.semantics['opcode'] == 'buffer_store':
            refs = [p.expr_ref for p in op.operands if p.role == 'address']
        elif isinstance(pos, int) and pos < len(op.operands):
            refs = [op.operands[pos].expr_ref]
        else:
            return set(module.storages), True
        for ref in refs:
            target = storage_target(module, ref)
            if target is None:
                return set(module.storages), True
            targets.add(target)
    return targets, False


class EffectTargets:
    """One conservative escape inventory per immutable source module.

    Unknown calls may write global/shared storage and every local allocation
    whose address escapes anywhere in the module. Unescaped local cells cannot
    be written by a pointer-bearing load into a different allocation. A handle
    whose target is unknown disables this narrowing. This only bounds writes;
    it does not explain the call, its returned value, or its memory contents.
    """
    def __init__(self, module):
        self.m = module
        exposed = {s for s, row in module.storages.items()
                   if not row['scope'].startswith('local') or row.get('input')}
        for e in module.expressions.values():
            # The pointer may escape through a cast, let, store, or another
            # transformation before reaching a call with a non-handle dtype.
            if e.symbol_ref:
                target = storage_target(module, e.expr_id)
                if target:
                    exposed.add(target)
            if e.opcode != 'Call':
                continue
            semantic, _ = describe(e.raw)
            if semantic['kind'] == 'address':
                target = storage_target(module, e.expr_id)
                if target:
                    exposed.add(target)
            for label, child in e.children:
                arg = module.expressions[child]
                if not label.startswith('arg:') or arg.dtype != 'handle' or arg.opcode == 'StringImm':
                    continue
                target = storage_target(module, child)
                if target is None:
                    exposed.update(module.storages)
                else:
                    exposed.add(target)
        self.opaque_targets = exposed

    def writes(self, op):
        return writes(self.m, op, self.opaque_targets)
