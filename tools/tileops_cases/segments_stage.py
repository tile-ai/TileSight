"""P3-B catalog summary; no C assembly or timing claim."""
from . import composition_stage
project = composition_stage.project

def outcome(row):
    return composition_stage.outcome(row, 'region-segments')

def summary(results):
    return composition_stage.summary(results, 'region-segments')

def write_ledger(results, path, totals):
    return composition_stage.write_ledger(results, path, totals, 'region-segments')
