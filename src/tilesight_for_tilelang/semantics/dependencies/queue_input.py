"""Bind actual vocabulary products to the recursive queue interpretation.

This is a transitional source bridge, not a second tile vocabulary. Work still
comes from the existing vocabulary. No data-transfer completeness is claimed.
"""
from ..contracts import QueueInterpretation
from .source_input import source_input
from .participants import summarize_participants
from .sync_facts import collect_sync_facts
from .queue_streams import rank_queue_streams
from .queue_completion import resolve_queue_completions
from .queue_owners import join_queue_owners


def interpret_queues(tree, context, collector, *, source=None):
    source = source or source_input(tree, context, collector)
    participants = summarize_participants(source.root)
    inventory = collect_sync_facts(participants)
    requirements = join_queue_owners(resolve_queue_completions(rank_queue_streams(inventory, participants)))
    bindings = tuple((owner.owner_id, *source.products[id(owner.product)]) for owner in participants.owners)
    return QueueInterpretation(requirements, bindings, source.reasons)
