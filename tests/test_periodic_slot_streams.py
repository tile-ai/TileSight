"""Alignment uses a proven barrier stream, not the allocation's array size."""

from types import SimpleNamespace as NS

import pytest

from tilesight_for_tilelang.model.graph.periodic_pipeline import _align_coordinates


def stream(slots=(0, 1, 2), allocation=6, lag=0):
    actions, events, generations = [], [], []
    for i in range(9):
        for actor, kind, value in (
            ("producer", "tma_submit", i),
            ("consumer", "mbarrier_wait", i - lag),
        ):
            coords = ((actor + "_loop", value),)
            actions.append(NS(actor_id=actor, kind=kind, iteration_coordinates=coords))
            events.append(
                NS(
                    event_id=f"{actor}:{i}",
                    actor_id=actor,
                    source_fact_id=actor,
                    iteration_coordinates=coords,
                )
            )
        generations.append(
            NS(
                generation_id=f"g:{i}",
                barrier_identity="storage",
                slot=slots[i % len(slots)],
                generation_number=i // len(slots),
                arrival_event_ids=(),
                async_completion_event_ids=(f"producer:{i}",),
                waiting_event_ids=(f"consumer:{i}",),
            )
        )
    return NS(
        actions=actions,
        events=events,
        generations=generations,
        contracts=[
            NS(barrier_buffer_id="storage", expected_arrivals_by_slot=(1,) * allocation)
        ],
    )


@pytest.mark.parametrize(
    "slots,allocation", [((0, 1, 2), 3), ((0, 1, 2), 6), ((3, 4, 5), 6), ((1, 3, 5), 8)]
)
@pytest.mark.parametrize("lag", [0, 1])
def test_ring_alignment_is_independent_of_unused_allocation(slots, allocation, lag):
    identity, coords = _align_coordinates(stream(slots, allocation, lag))
    assert identity == "storage"
    assert {c.actor_id: c.offset for c in coords} == {"producer": 0, "consumer": lag}
    assert all(len(c.generation_ids) == 9 for c in coords)


def test_inconsistent_waiter_offset_is_rejected():
    value = stream()
    value.events[-1].iteration_coordinates = (("consumer_loop", 99),)
    with pytest.raises(ValueError, match="no_barrier_links"):
        _align_coordinates(value)


def test_uncovered_consumer_iteration_is_rejected():
    value = stream()
    value.generations[-1].waiting_event_ids = ()
    with pytest.raises(ValueError, match="no_barrier_links"):
        _align_coordinates(value)
