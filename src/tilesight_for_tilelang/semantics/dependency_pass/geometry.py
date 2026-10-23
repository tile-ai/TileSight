"""Finite rectangular domains for the regional algebra, not an index parser."""
from dataclasses import dataclass


@dataclass(frozen=True)
class Box:
    bounds: tuple

    def __post_init__(self):
        if any(type(lo) is not int or type(hi) is not int or hi < lo for lo, hi in self.bounds):
            raise ValueError('box bounds must be ordered integer pairs')

    @property
    def empty(self):
        return any(lo == hi for lo, hi in self.bounds)


def intersection(left, right):
    if len(left.bounds) != len(right.bounds):
        raise ValueError('intersection needs a common coordinate frame')
    bounds = tuple((max(a, c), min(b, d)) for (a, b), (c, d) in zip(left.bounds, right.bounds))
    if left.empty or right.empty or any(lo >= hi for lo, hi in bounds):
        return None
    return Box(bounds)


def subtract(left, right):
    """Disjoint slabs of left minus right, without point enumeration."""
    if left.empty:
        return ()
    common = intersection(left, right)
    if common is None:
        return (left,)
    remainder, pieces = list(left.bounds), []
    for axis, ((lo, hi), (cut_lo, cut_hi)) in enumerate(zip(left.bounds, common.bounds)):
        if lo < cut_lo:
            slab = list(remainder)
            slab[axis] = (lo, cut_lo)
            pieces.append(Box(tuple(slab)))
        if cut_hi < hi:
            slab = list(remainder)
            slab[axis] = (cut_hi, hi)
            pieces.append(Box(tuple(slab)))
        remainder[axis] = (cut_lo, cut_hi)
    return tuple(pieces)


@dataclass(frozen=True)
class Conditions:
    """A conjunction of structural binary-choice identities, not expression text."""
    arms: tuple = ()

    def __post_init__(self):
        names = [name for name, _ in self.arms]
        if len(set(names)) != len(names) or any(type(arm) is not bool for _, arm in self.arms):
            raise ValueError('conditions require unique choice identities and Boolean arms')

    def intersect(self, other):
        choices = dict(self.arms)
        for name, arm in other.arms:
            if name in choices and choices[name] != arm:
                return None
            choices[name] = arm
        return Conditions(tuple(sorted(choices.items())))

    def subtract(self, other):
        """Disjoint choice cubes for self AND NOT other."""
        if self.intersect(other) is None:
            return (self,)
        prefix, pieces = dict(self.arms), []
        for name, arm in other.arms:
            if name not in prefix:
                pieces.append(Conditions(tuple(sorted((*prefix.items(), (name, not arm))))))
                prefix[name] = arm
        return tuple(pieces)
