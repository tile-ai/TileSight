"""Finite arithmetic progressions used for protocol occurrences, not unrolling.

The index of a progression is private to that progression. Source loop
coordinates and protocol generations are separate affine maps of that index.
"""
from dataclasses import dataclass
from math import gcd


@dataclass(frozen=True)
class Series:
    first: int
    step: int
    count: int

    def __post_init__(self):
        if self.step < 0 or self.count < 0:
            raise ValueError('invalid finite progression')

    @property
    def last(self):
        return self.first + self.step * (self.count - 1)

    def before(self, coordinate):
        if self.step==0:
            return self.count if coordinate>self.first else 0
        return min(self.count, max(0, (coordinate - self.first + self.step - 1) // self.step))


def equal_values(a, b):
    """Return index progressions selecting equal values, or None.

    Solves a.first+a.step*i == b.first+b.step*j exactly, with finite bounds.
    No occurrence list is constructed, including for very large loop counts.
    """
    if not a.count or not b.count:
        return None
    if not a.step or not b.step:
        raise ValueError('equality join requires occurrence sets, not constant coordinate maps')
    d = gcd(a.step, b.step)
    delta = b.first - a.first
    if delta % d:
        return None
    m, n = a.step // d, b.step // d
    i0 = ((delta // d) * pow(m, -1, n)) % n if n != 1 else 0
    j0 = (a.first + a.step * i0 - b.first) // b.step
    lower = max((-i0 + n - 1) // n, (-j0 + m - 1) // m)
    upper = min((a.count - 1 - i0) // n, (b.count - 1 - j0) // m)
    if upper < lower:
        return None
    count = upper - lower + 1
    return Series(i0 + lower*n, n, count), Series(j0 + lower*m, m, count)


def select(values, indices):
    return Series(values.first + values.step*indices.first,
                  values.step*indices.step, indices.count)


def predecessors(source,target,lower=1,upper=None):
    """Nearest source occurrence for each target, within a distance interval.

    Returns paired affine index maps. A zero source step holds the last finite
    definition across arbitrarily many later target rounds. Splitting is by
    residue classes, never by the number of kernel iterations.
    """
    if not source.count or not target.count:return ()
    if source.step<=0 or target.step<=0:raise ValueError('expected occurrence sets')
    if upper is None:upper=target.last-source.first
    if upper<lower:return ()
    period=source.step//gcd(source.step,target.step)
    increment=target.step*period//source.step
    pairs=[]
    for residue in range(min(period,target.count)):
        count=(target.count-1-residue)//period+1
        first_target=target.first+target.step*residue
        first_source=(first_target-lower-source.first)//source.step
        # ceil(-first_source/increment)
        begin=max(0,-(first_source//increment))
        end=min(count-1,(source.count-1-first_source)//increment)
        delta=first_target-source.first-source.step*first_source
        if begin<=end and lower<=delta<=upper:
            pairs.append((Series(first_source+increment*begin,increment,end-begin+1),
                          Series(residue+period*begin,period,end-begin+1)))
        # Beyond the final source occurrence, the same definition stays live.
        begin=max(0,(source.count-1-first_source)//increment+1)
        end=min(count-1,(upper+source.last-first_target)//(target.step*period))
        if begin<=end:
            pairs.append((Series(source.count-1,0,end-begin+1),
                          Series(residue+period*begin,period,end-begin+1)))
    return tuple(pairs)


def successors(source,target):
    """Nearest strictly later target for each source occurrence."""
    reverse_source=Series(-source.last,source.step,source.count)
    reverse_target=Series(-target.last,target.step,target.count)
    result=[]
    for a,b in predecessors(reverse_target,reverse_source):
        # Reverse both maps together to restore increasing original time.
        def reverse(indices,size):
            return Series(size-1-indices.last,indices.step,indices.count)
        result.append((reverse(b,source.count),reverse(a,target.count)))
    return tuple(result)
