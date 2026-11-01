"""Source-local protocol counters, computed before generation selection."""
from collections import defaultdict
from dataclasses import replace
from ..domains import affine_rank, DomainPending
from .contracts import Stream

ARRIVALS = ('arrival', 'async_arrival', 'arrive_wait')


def build_streams(inventory, events, rounds):
    order = {e.event_id:i for i,e in enumerate(events)}
    groups = defaultdict(list)
    for effect in inventory.effects:
        if effect.requirements:
            continue
        channels = (['arrival'] if effect.kind in ARRIVALS else [])
        if effect.kind in ('wait','arrive_wait'):
            channels.append('wait')
        for channel in channels:
            groups[(effect.key,effect.cell,channel)].append(effect)
    streams=[]
    for (key,cell,channel), effects in groups.items():
        ranked, requirements = [], []
        peers=[e.occurrence for e in effects]
        for effect in effects:
            try:
                rank=affine_rank(effect.occurrence,peers,order,rounds)
                ranked.append(replace(effect,rank=rank))
            except DomainPending as exc:
                requirements.append((effect.occurrence.event.event_id,str(exc)))
        streams.append(Stream('protocol-stream:'+str(len(streams)),key,cell,
                              channel,tuple(ranked),tuple(requirements)))
    return tuple(streams)
