# Historical reproducer inputs

`dag-lowering-contract-v1.json` is the retained contract watched by the DAG
anchor reproducer. The checker's audited-path list points here; its validation
rules are unchanged.

`source-relu-sum-cupti-20260909.json` remains the exact historical input to
`experiments/drivers/summarize_source_wave_cache_research.py`. It was moved from
documentation without changing its source hashes, measurements, or assumptions.

The reproducer still requires compatible source/environment evidence. Moving
these JSON files does not waive those checks or rerun a GPU experiment. Original
context is available in Git at `6fdee71`; important comparisons are retained as
separate delivery evidence. `.gitattributes` preserves this input's raw bytes.
