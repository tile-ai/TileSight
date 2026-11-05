"""Effective additions in TileLang CUDA's 32-lane InclusiveScanLine."""


def segmented_scan_adds(length, reverse=False):
    if type(length) is not int or length < 0:
        return None
    full, tail = divmod(length, 32)
    within = full * 129 + sum(max(tail - d, 0) for d in (1, 2, 4, 8, 16))
    first = (tail or min(length, 32)) if reverse else min(length, 32)
    return within + max(length - first, 0)
