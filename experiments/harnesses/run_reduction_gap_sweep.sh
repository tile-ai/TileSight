#!/usr/bin/env bash
set -euo pipefail

# Exact (semantic_threads, reduction-axis extent) pairs observed as cost gaps
# in the 2026-09-02 TileOps census.  Row count is a calibration workload size;
# the reduction model explicitly treats independent rows as linear work items.

harness=${WORK_SWEEP_HARNESS:-$(dirname "$0")/run_work_primitive_sweep.sh}
output_root=${OUTPUT_DIR:-results/reduction_gap_sweep}
counts=${CHAIN_ITERATIONS_VALUES:-"4 16 64 128"}
start_case=${START_CASE:-1}
case_index=0

run_case() {
  local kind=$1
  local rows=$2
  local columns=$3
  local threads=$4
  case_index=$((case_index + 1))
  if (( case_index < start_case )); then
    return
  fi
  OUTPUT_DIR="$output_root/${kind}-t${threads}-${rows}x${columns}" \
  MODES="reduce_${kind}" \
  ROWS="$rows" \
  COLUMNS="$columns" \
  THREADS="$threads" \
  CHAIN_ITERATIONS_VALUES="$counts" \
  "$harness"
}

run_case sum 64 32 32
run_case sum 64 64 128
run_case sum 32 256 128
run_case sum 2 4096 128
run_case sum 1 8192 128
run_case sum 16 256 256
run_case max 64 64 128
run_case max 16 256 256
run_case max 8 512 128
