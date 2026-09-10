"""Diagnostic only: replay frozen source profiles with explicit memory util=1."""
from functools import wraps
from pathlib import Path
import runpy
import sys

from tilesight_for_tilelang.backends.tilesight_h200.capabilities import load_official_tilesight

loaded = load_official_tilesight()
overlap = loaded.modules['tilesight.fused_op_pipeline_wave.overlap_analysis']
original = overlap.make_op_group


@wraps(original)
def explicit_memory(*args, **kwargs):
    kwargs['max_util'] = 1.0
    return original(*args, **kwargs)


root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(root / 'tools'))
overlap.make_op_group = explicit_memory
try:
    runpy.run_path(str(root / 'tools/compare_corrected_large_kernel_model.py'), run_name='__main__')
finally:
    overlap.make_op_group = original
