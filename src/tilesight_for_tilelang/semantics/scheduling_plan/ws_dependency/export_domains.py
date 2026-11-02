"""Publish P2 occurrence products; downstream consumers do not run this parser."""
from .contracts import EventDomain
from .data_domains import data_occurrences
from .domains import DomainPending


def export_event_domains(events, rounds):
    result = []
    for event in events:
        axis = event.loop_refs[0] if len(event.loop_refs) == 1 else None
        if event.disposition == 'inactive':
            result.append(EventDomain(event.event_id, axis, status='inactive'))
            continue
        if event.disposition != 'active' or len(event.loop_refs) > 1:
            result.append(EventDomain(event.event_id, axis,
                issues=('event_occurrence_source_unresolved',)))
            continue
        assumptions = []
        try:
            values = data_occurrences(event, rounds, assumptions)
            coordinates = tuple(value.coordinates for value in values)
            result.append(EventDomain(event.event_id, axis, coordinates,
                'resolved' if coordinates else 'empty', tuple(assumptions)))
        except DomainPending as error:
            result.append(EventDomain(event.event_id, axis, issues=(str(error),)))
    return tuple(result)
