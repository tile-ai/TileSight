"""Finite arithmetic progressions used for protocol proofs, not event copies."""
from math import gcd


def last(row):
    return row['first'] + (row['count'] - 1) * row['step']


def intersection(a, b):
    """Return the common values of two finite, increasing progressions."""
    lo, hi = max(a['first'], b['first']), min(last(a), last(b))
    if lo > hi:
        return None
    x, y = a['step'], b['step']
    g = gcd(x, y)
    delta = b['first'] - a['first']
    if delta % g:
        return None
    modulus = y // g
    offset = 0 if modulus == 1 else delta // g * pow(x // g, -1, modulus) % modulus
    first, step = a['first'] + x * offset, x * modulus
    first += (lo - first + step - 1) // step * step
    return None if first > hi else dict(first=first, step=step, count=(hi-first)//step+1)


def lattice(rows):
    """Prove the union is one contiguous progression, with no duplicate visit."""
    if not rows:
        return None
    first = min(r['first'] for r in rows)
    end = max(last(r) for r in rows)
    step = 0
    for r in rows:
        step = gcd(step, r['first']-first)
        if r['count'] > 1:
            step = gcd(step, r['step'])
    step = step or 1
    if any(intersection(a,b) for i,a in enumerate(rows) for b in rows[i+1:]):
        return None
    count = sum(r['count'] for r in rows)
    if count != (end-first)//step+1:
        return None
    return dict(first=first,step=step,count=count)
