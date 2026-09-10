#!/usr/bin/env bash
set -eu
cd /home/ang.gao/tilesight-variable-table-T6m5l0
export CUDA_VISIBLE_DEVICES=1
export TILELANG_DISABLE_CACHE=1
export PYTHONPATH=/home/ang.gao/tilesight-variable-table-T6m5l0/src:/home/ang.gao/tileops-verified-z8Crl8/TileOPs/src
export TILESIGHT_SOURCE_ROOT=/home/ang.gao/tilesight-official-clean-48e4158-sw7etf/TileSight_author
scan_python=/home/ang.gao/miniforge3/envs/tilesight-tl012/bin/python
"$scan_python" tools/run_large_tileops_scan.py \
  --inventory large-only-scan/expanded-selection.json \
  --tileops-root /home/ang.gao/tileops-verified-z8Crl8/TileOPs \
  --output /home/ang.gao/tilesight-variable-table-T6m5l0/large-only-scan/model-expanded \
  --reuse-runs large-only-scan/model-pass2 large-only-scan/model-collection-retry \
  > large-only-scan/model-expanded.log 2>&1
"$scan_python" tools/run_large_tileops_cupti.py \
  --model-dir /home/ang.gao/tilesight-variable-table-T6m5l0/large-only-scan/model-expanded \
  --tileops-root /home/ang.gao/tileops-verified-z8Crl8/TileOPs \
  --output /home/ang.gao/tilesight-variable-table-T6m5l0/large-only-scan/cupti-expanded \
  > large-only-scan/cupti-expanded.log 2>&1
