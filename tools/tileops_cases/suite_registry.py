"""Explicit fixed catalogs; no discovery or implicit upstream updates."""
from pathlib import Path

BASELINE = 'baseline'
SUITES = (BASELINE, 'tileops-v0.1.0')


def suite_root(name=BASELINE):
    root = Path(__file__).resolve().parent
    if name not in SUITES:
        raise ValueError(f'unknown fixed TileOps suite: {name}')
    return root if name == BASELINE else root / 'suites' / name
