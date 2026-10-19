"""Decode addressed synchronization facts on the existing recursive tree.

No generation matching, dependency search, participant enumeration or timing.
Unexpanded operands remain attached to every event for later interpretation.
"""

from ..contracts import SyncIdentity, SyncDeclaration, SyncEffect, SyncInventory
from ..operations import (EFFECT_ARITY, TILE_FAMILIES, _SYNC_CALLS,
                          REGISTER_CONTROL, COLLECTIVES, ADDRESS_CALLS,
                          capture_operand, pure_value_call)
from ...errors import Refusal
from .regions import _same, _integer, _true
from .sequence import _gap
from .domains import constant
from .scalars import evaluation_operands


def collect_sync_facts(participants):
    from tilelang import tvm
    t = tvm.tirx
    root = participants.root
    declarations, effects, gaps = [], [], []
    named = {}
    owners = {}
    for owner in participants.owners:
        owners.setdefault((owner.source, id(owner.domain)), []).append(owner.owner_id)

    def gap(node, reason):
        gaps.append(_gap(node.source, reason))

    def captured(value, domain, *, address=False):
        # Original operands are retained too. Capturing is not a finite-width
        # relation proof; later equation normalization validates its arithmetic.
        return capture_operand(value, domain.expression_context.fork(), address)

    def address(node, value, visible):
        if not isinstance(value, t.BufferLoad) or len(value.indices) != 1:
            gap(node, 'sync_handle_form_not_interpreted')
            return None, None
        matching = [d for d in visible if _same(d.identity.allocation, value.buffer.data)]
        if not matching:
            gap(node, 'sync_declaration_not_found_in_scope')
            return None, None
        declaration = matching[-1]
        # Buffer views can share a data Var and still address a different slot.
        predicate = getattr(value,'predicate',None)
        if (not _same(declaration.buffer, value.buffer) or value.buffer.strides or
                (predicate is not None and not _true(predicate,node.domain.expression_context)) or
                _integer(value.buffer.elem_offset) != 0 or value.buffer.scope() != 'shared.barrier'):
            gap(node, 'sync_handle_view_or_scope_not_interpreted')
            return declaration.identity, None
        return declaration.identity, captured(value.indices[0], node.domain)

    def named_identity(node, number):
        value = constant(number, node.domain)
        if value is None:
            gap(node, 'named_sync_identity_not_resolved')
            return None
        physical = [a for a in node.domain.axes if a.execution=='thread']
        scope = physical[0].source if physical else root.source
        key = (scope,value)
        if key not in named:
            identity = SyncIdentity(len(declarations), scope, 'named', named_id=value)
            declarations.append(SyncDeclaration(identity, root.domain))
            named[key] = identity
        return named[key]

    def leaf(node, visible):
        if node.syntax is None:
            return
        call = node.syntax.attribute('value')
        root_call = call if node.kind=='evaluate' and isinstance(call,t.Call) else None
        nested = []
        operands = evaluation_operands(node.syntax,node.domain)
        if root_call is not None:
            operands += tuple((root_call.annotations or {}).values())
        for expression in operands:
            if isinstance(expression,t.PrimExpr):
                t.stmt_functor.post_order_visit(expression, lambda v: nested.append(v)
                    if isinstance(v,t.Call) and not _same(v,root_call) and
                    not pure_value_call(str(getattr(v.op,'name',''))) and
                    str(getattr(v.op,'name','')) not in ADDRESS_CALLS else None)
        if nested:
            gap(node,'embedded_sync_order_not_interpreted')
        if root_call is None:
            return
        name = str(getattr(call.op, 'name', ''))
        args = tuple(call.args)
        annotations = tuple((str(k),v) for k,v in (call.annotations or {}).items())
        ann = dict(annotations)
        attached = tuple(owners.get((node.source, id(node.domain)), ()))
        next_index = 0

        def emit(kind, **kwargs):
            nonlocal next_index
            if kwargs.get('origin')=='tile_implicit' and len(kwargs.get('owner_ids',()))!=1:
                gap(node,'tile_owner_not_identified')
            effects.append(SyncEffect(node.source, next_index, name, kind, node.domain,
                operands=args, annotations=annotations, **kwargs))
            next_index += 1

        def scalar(index):
            return captured(args[index], node.domain)

        def tma_issuer():
            tx = [a for a in node.domain.axes if a.physical_tag=='threadIdx.x']
            scope = ann.get('leader_scope_threads')
            if scope is None:
                bounds = node.domain.expression_context.ranges.get(tx[-1].variable) if tx else None
                scope = bounds.extent if bounds is not None else None
            else:
                scope = captured(scope,node.domain)
                n = constant(ann['leader_scope_threads'],node.domain)
                if n is None or n <= 0 or n % 32:
                    gap(node,'tma_leader_scope_not_interpreted')
            if scope is None:
                gap(node,'tma_leader_scope_not_interpreted')
            return dict(leader_scope=scope,
                contribution='canonical_warp_mod_ceil_scope32_then_elect_active_lane')

        expected = EFFECT_ARITY.get(name)
        if expected is not None and len(args) not in expected:
            gap(node, 'sync_call_arity_not_interpreted')
            return
        if name in ('tl.mbarrier_wait_parity', 'tirx.ptx_arrive_barrier',
                    'tl.mbarrier_expect_tx', 'tirx.ptx_arrive_barrier_expect_tx'):
            identity, slot = address(node,args[0],visible)
            fields = dict(mechanism='mbarrier', identity=identity, slot=slot)
            if name == 'tl.mbarrier_wait_parity':
                emit('wait', parity=scalar(1), **fields)
            elif name == 'tl.mbarrier_expect_tx':
                emit('expect_transaction', transaction_bytes=scalar(1), **fields)
            else:
                if name.endswith('_expect_tx'):
                    emit('expect_transaction', transaction_bytes=scalar(1), **fields)
                emit('arrive', contribution='each_participating_thread', **fields)
        elif name in ('tl.named_barrier_arrive','tirx.tvm_storage_sync'):
            if name == 'tl.named_barrier_arrive':
                identity, count = named_identity(node,args[0]), scalar(1)
                kind = 'arrive'
            else:
                if not isinstance(args[0],t.StringImm) or args[0].value not in ('shared','shared.dyn'):
                    gap(node,'storage_sync_scope_not_interpreted')
                    return
                identity = named_identity(node,args[1] if len(args)>1 else t.IntImm('int32',0))
                count = scalar(2) if len(args)>2 else None
                kind = 'arrive_wait'
            emit(kind, mechanism='named', identity=identity, expected_count=count,
                 contribution='each_participating_thread')
        elif name in ('tl.wait_wgmma','tl.warpgroup_wait','tl.warpgroup_commit_batch'):
            emit('commit' if name.endswith('commit_batch') else 'group_wait',
                 mechanism='wgmma', group_limit=scalar(0) if args else None)
        elif name in ('tl.warpgroup_fence_operand','tl.warpgroup_arrive','tl.fence_proxy_async'):
            emit('operand_fence' if name.endswith('fence_operand') else 'issue_fence'
                 if name.endswith('arrive') else 'proxy_fence',
                 mechanism='wgmma' if name != 'tl.fence_proxy_async' else 'async_proxy')
        elif name == 'tl.tileop.wgmma_gemm':
            if len(args) != 19:
                gap(node,'wgmma_tile_schema_not_interpreted')
                return
            emit('commit',mechanism='wgmma',owner_ids=attached,origin='tile_implicit')
            limit = scalar(15)
            value = constant(args[15],node.domain)
            if value is None:
                gap(node,'wgmma_internal_wait_not_resolved')
            elif value >= 0:
                emit('group_wait',mechanism='wgmma',group_limit=limit,
                     owner_ids=attached,origin='tile_implicit')
        elif name == 'tl.tileop.tma_copy':
            if len(args) != 2:
                gap(node,'tma_tile_schema_not_interpreted')
                return
            regions = tuple(captured(a,node.domain,address=True) for a in args)
            buffers = []
            for region in regions:
                if (not isinstance(region,t.Call) or str(getattr(region.op,'name','')) not in
                        ('tl.tileop.region','tl.region') or not region.args or
                        not isinstance(region.args[0],t.BufferLoad)):
                    gap(node,'tma_payload_region_not_interpreted')
                    return
                buffers.append(region.args[0].buffer)
            if buffers[0].scope() == 'global' and buffers[1].scope() in ('shared','shared.dyn'):
                identity, slot = address(node,ann.get('barrier'),visible)
                fields = dict(mechanism='tma_load',identity=identity,slot=slot,
                    owner_ids=attached,origin='tile_implicit',
                    payload_regions=regions,payload_rule='tilelang_tma_payload_conversion_required',**tma_issuer())
                emit('expect_transaction',**fields)
                emit('transaction_complete',**fields)
                arrive = constant(ann.get('emit_arrive',t.IntImm('int32',0)),node.domain)
                if arrive is None:
                    gap(node,'tma_emit_arrive_not_resolved')
                elif arrive:
                    emit('arrive',**fields)
            elif buffers[0].scope() in ('shared','shared.dyn') and buffers[1].scope() == 'global':
                emit('commit',mechanism='tma_store',owner_ids=attached,origin='tile_implicit',
                     payload_regions=regions,payload_rule='tilelang_tma_payload_conversion_required',**tma_issuer())
            else:
                gap(node,'tma_copy_direction_not_interpreted')
        elif name in REGISTER_CONTROL or name in COLLECTIVES:
            pass  # retained source facts; not an addressed-barrier/group event
        elif name in _SYNC_CALLS or name in ('tl.tileop.gemm','tl.tileop.gemm_py','tl.tileop.async_copy'):
            gap(node,'sync_mechanism_not_interpreted:'+name)
        elif name not in TILE_FAMILIES and not pure_value_call(name):
            gap(node,'sync_leaf_semantics_not_interpreted:'+name)

    def walk(node, visible):
        if node.domain.empty:
            return
        if node.kind == 'block' and node.syntax is not None:
            annotation = dict(node.syntax.attribute('annotations', {})).get('barrier_init')
            allocated = node.syntax.attribute('alloc_buffers',())
            local = []
            for data, counts in (annotation or {}).items():
                matches = [b for b in allocated if _same(b.data,data)]
                if len(matches)!=1:
                    gap(node,'sync_declaration_buffer_not_identified')
                    continue
                buffer = matches[0]
                if len(buffer.shape)!=1 or _integer(buffer.shape[0])!=len(counts):
                    gap(node,'sync_declaration_slots_not_interpreted')
                identity = SyncIdentity(len(declarations),node.source,'mbarrier',data)
                declaration = SyncDeclaration(identity,node.domain,buffer,
                    tuple(captured(c,node.domain) for c in counts),0,tuple(counts))
                declarations.append(declaration)
                local.append(declaration)
            visible = visible + tuple(local)
        for reason in node.gaps:
            if not reason.startswith('block_effect_deferred:'):
                gap(node,'sync_context_not_interpreted:'+reason)
        try:
            leaf(node,visible)
        except Refusal as error:
            gap(node,'sync_operand_not_interpreted:'+error.code)
        for _,child in node.children:
            walk(child,visible)

    walk(root,())
    return SyncInventory(root,tuple(declarations),tuple(effects),tuple(dict.fromkeys(gaps)))
