"""Detached stage reports, including effects which cannot yet form a flip."""
from .....progress import fact


def effect_row(effect):
    occurrence=effect.occurrence
    return dict(event_id=occurrence.event.event_id,operation_ref=occurrence.event.endpoint_ref,
        call=occurrence.event.operation.site.name,kind=effect.kind,barrier=effect.key,
        threshold=effect.threshold,participants=effect.cell,weight=effect.weight,
        weight_semantics='elected' if effect.contribution_weight is not None else 'per_participating_thread',
        loop_ref=occurrence.loop,coordinates=occurrence.coordinates,phase=effect.phase,
        counter=effect.rank,requirements=effect.requirements,
        work_ownership=occurrence.event.source.work_ownership)


def barrier_report(result):
    if result is None:return None
    return fact(dict(schema='ws-barrier-state/v1',
        normalization=dict(status='partial' if result.inventory.requirements else 'complete',
            effects=[effect_row(e) for e in result.inventory.effects],requirements=result.inventory.requirements),
        streams=dict(status='partial' if any(s.requirements for s in result.streams) else 'complete',
            counter_semantics='source_local_occurrence_ordinal; not_barrier_generation',
            items=[dict(stream_id=s.stream_id,barrier=s.key,participants=s.cell,channel=s.channel,
                effects=[effect_row(e) for e in s.effects],requirements=s.requirements) for s in result.streams]),
        generations=dict(status='partial' if result.findings else 'complete',
            items=[dict(plan_id=p.plan_id,barrier=p.key,threshold=p.threshold,streams=p.streams,
                rule=p.rule,credits_per_strand_generation=p.batch,
                membership_basis=('finite_named_source_order_and_sync_release_certificate; '
                    'conditional_membership_not_program_liveness'
                    if p.rule=='ordered_named_certified' else
                    'fixed_strand_grouping_assumption' if p.key[2]=='named' else p.rule),
                closed_generations=p.closed_generations,
                pending_effects=[effect_row(e) for e in p.pending_effects],
                status='partial' if p.requirements else 'complete',requirements=p.requirements,
                arrival_maps=[effect_row(e) for e in p.arrivals],
                wait_maps=[effect_row(e) for e in p.waits],
                transaction_maps=[effect_row(e) for e in p.transactions]) for p in result.generations]),
        projection=dict(flip_count=len(result.flips),relation_count=len(result.relations),
                        initial_satisfactions=result.initial,requirements=result.findings)))
