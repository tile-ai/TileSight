"""Uniform CTA copy-group protocol; timing and addresses have other owners.

Rectangles are supplied by the existing access-image proof. Completion of a
group is distinct from publication at a full CTA storage barrier.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class CopyRequest:
    completion: str
    destinations: tuple  # (buffer identity, proved rectangular intervals)


def overlaps(left, right):
    lb, li = left
    rb, ri = right
    if lb != rb:
        return False
    # Unknown/rank-inconsistent images must not prove independence.
    return len(li) != len(ri) or all(a < d and c < b for (a, b), (c, d) in zip(li, ri))


class CopyGroups:
    def __init__(self):
        self.uncommitted = []
        self.pending = []
        self.completed = []

    def check_accesses(self, regions):
        requests = [
            *self.uncommitted,
            *self.completed,
            *(request for group in self.pending for request in group),
        ]
        if any(
            overlaps(a, b)
            for a in regions
            for request in requests
            for b in request.destinations
        ):
            raise ValueError("cp_async_access_before_completion_and_publication")

    def issue(self, completion, destinations):
        if not destinations:
            raise ValueError("cp_async_copy_destination_missing")
        self.check_accesses(destinations)
        self.uncommitted.append(CopyRequest(completion, tuple(destinations)))

    def commit(self):
        # Empty commits still occupy an ordinal in wait_group(N).
        self.pending.append(tuple(self.uncommitted))
        self.uncommitted.clear()

    def wait(self, limit):
        if type(limit) is not int or not 0 <= limit <= 7:
            raise ValueError("invalid_cp_async_pending_limit")
        count = max(0, len(self.pending) - limit)
        released = tuple(request for group in self.pending[:count] for request in group)
        del self.pending[:count]
        self.completed.extend(released)
        return tuple(request.completion for request in released)

    def publish(self):
        # A barrier alone does NOT complete still-pending/uncommitted copies.
        self.completed.clear()

    @property
    def unfinished(self):
        return bool(self.uncommitted or self.completed or any(self.pending))

    @property
    def active(self):
        return self.unfinished
