"""Normalize P1 facts; retain incomplete effects beside resolved effects."""
from collections import defaultdict
from math import prod
from ..domains import DomainPending, occurrences
from ..protocol_values import scalar
from ....participant_domains import integer
from .contracts import Effect, Inventory, Requirement
from ...ws.tma_facts import DESCRIPTOR_ARRIVAL_RULES


def known_bindings(protocol, scope):
    """Retain every known target even when an effect cannot be interpreted."""
    result=[]
    for _,address in protocol.addresses:
        slot=None
        if len(address.indices)==1 and not address.strides:
            index,base=integer(address.indices[0].value),integer(address.element_offset)
            if index is not None and base is not None:slot=(index+base,)
        result.append((address.storage_ref,slot))
    name=protocol.call_name.split('.')[-1]
    if not result and name in ('named_barrier_arrive','tvm_storage_sync') and protocol.scalars:
        path=('arg:0',) if name=='named_barrier_arrive' else ('arg:1',)
        values=[integer(s.value) for s in protocol.scalars if s.path[-1:]==path]
        slot=(values[0],) if len(values)==1 and values[0] is not None else None
        result.append((scope.scope_id+':named',slot))
    return tuple(dict.fromkeys(result)) or ((None,None),)


def normalize(scope, events, rounds):
    protocols={p.operation_ref:p for p in scope.protocol_inputs}
    declarations=defaultdict(list)
    for d in scope.barrier_declarations:
        declarations[d.storage_ref].append(d)
    effects, requirements=[],[]
    for event in events:
        p=protocols.get(event.endpoint_ref)
        if p is None or event.disposition=='inactive':
            continue
        name=p.call_name.split('.')[-1]
        if event.disposition!='active':
            requirements.extend(Requirement(event.event_id,'protocol_event_unresolved:'+name,storage,slot)
                for storage,slot in known_bindings(p,scope))
            continue
        storage,slot=None,None
        try:
            elected=None
            unresolved=()
            if p.addresses:
                storage=p.addresses[0][1].storage_ref
                if len(p.addresses)!=1:
                    raise DomainPending('multiple_barrier_addresses_pending')
                _,address=p.addresses[0]
                if len(address.indices)==1 and not address.strides:
                    index,base=integer(address.indices[0].value),integer(address.element_offset)
                    if index is not None and base is not None:slot=(index+base,)
                ds=declarations.get(storage,())
                if not ds:raise DomainPending('barrier_initialization_missing')
                if len(ds)!=1:raise DomainPending('barrier_initialization_epoch_pending')
                declaration=ds[0]
                if name in ('mbarrier_wait_parity','ptx_wait_barrier'):
                    kind,values='wait',(scalar(p,('arg:1',)),)
                elif name in ('ptx_arrive_barrier','mbarrier_arrive'):
                    kind,values='arrival',()
                elif name=='ptx_cp_async_barrier_noinc':
                    kind,values='async_arrival',()
                elif name in ('tma_copy','copy'):
                    kind,values='transaction',()
                    emit=[s for s in p.scalars if s.path[-1]=='annotation/emit_arrive']
                    if emit and integer(emit[0].value)!=0:
                        if integer(emit[0].value) is None:
                            unresolved=('TMA_emit_arrive_unresolved',)
                        elif p.arrival_rule not in DESCRIPTOR_ARRIVAL_RULES or not p.election:
                            unresolved=('TMA_arrival_lowering_variant_unresolved',)
                        elif len(p.election[1])!=1:
                            unresolved=('TMA_multiple_leader_transactions_pending',)
                        else:elected=1
                        if unresolved:kind='transaction_intent'
                else:raise DomainPending('addressed_protocol_semantics_pending:'+name)
                indices=tuple(s.value for s in address.indices)
                if len(indices)!=1 or address.strides:
                    raise DomainPending('barrier_physical_address_projection_pending')
                offset=integer(address.element_offset)
                if offset is None or indices[0] is None:
                    raise DomainPending('barrier_element_offset_unresolved')
                for occurrence in occurrences(event,rounds,(indices[0]+offset,)+values):
                    slot=(occurrence.values[0],)
                    if not 0<=slot[0]<len(declaration.thresholds):
                        raise DomainPending('barrier_slot_outside_declaration')
                    threshold=integer(declaration.thresholds[slot[0]])
                    if threshold is None or threshold<=0:
                        raise DomainPending('barrier_threshold_unresolved')
                    key=(storage,slot,'mbarrier')
                    effects.append(Effect(occurrence,kind,key,threshold,
                        occurrence.values[1] if values else None,requirements=unresolved))
                    for reason in unresolved:
                        requirements.append(Requirement(event.event_id,reason,storage,slot))
                    if elected is not None:
                        effects.append(Effect(occurrence,'arrival',key,threshold,contribution_weight=elected))
            elif name in ('named_barrier_arrive','tvm_storage_sync'):
                storage=scope.scope_id+':named'
                if name=='tvm_storage_sync':
                    if not p.scalars:
                        storage=scope.scope_id+':cta';slot=(0,)
                        original=event.operation.participants
                        arguments=event.operation.sync_arguments
                        if len(arguments)!=1 or getattr(arguments[0],'value',arguments[0])!='shared':
                            raise DomainPending('CTA_barrier_storage_kind_pending')
                        if original is None or not original.all_threads or original.box.empty:
                            raise DomainPending('CTA_barrier_participant_meeting_pending')
                        threshold=prod(hi-lo for lo,hi in original.box.bounds)
                        for occurrence in occurrences(event,rounds):
                            effects.append(Effect(occurrence,'arrive_wait',(storage,slot,'cta'),threshold))
                        continue
                    identity=scalar(p,('arg:1',))
                    if integer(identity) is not None:slot=(integer(identity),)
                    values=(identity,scalar(p,('arg:2',)))
                    kind='arrive_wait'
                else:
                    identity=scalar(p,('arg:0',))
                    if integer(identity) is not None:slot=(integer(identity),)
                    values=(identity,scalar(p,('arg:1',)))
                    kind='arrival'
                for occurrence in occurrences(event,rounds,values):
                    identity,threshold=occurrence.values
                    slot=(identity,)
                    if threshold<=0:raise DomainPending('named_barrier_threshold_unresolved')
                    effects.append(Effect(occurrence,kind,(storage,slot,'named'),threshold))
            elif name not in ('wait_wgmma','wgmma_gemm','warpgroup_fence_operand','set_max_nreg','no_set_max_nreg',
                              'ptx_commit_group','fence_proxy_async'):
                raise DomainPending('WS_protocol_completion_pending:'+name)
        except DomainPending as exc:
            targets=known_bindings(p,scope) if len(p.addresses)>1 else ((storage,slot),)
            requirements.extend(Requirement(event.event_id,str(exc),sr,sl) for sr,sl in targets)
    for boundary in scope.incoming_boundaries:
        requirements.append(Requirement(boundary,'incoming_protocol_boundary_state_pending'))
    return Inventory(tuple(effects),tuple(dict.fromkeys(requirements)))
