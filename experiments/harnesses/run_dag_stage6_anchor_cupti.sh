#!/usr/bin/env bash
set -euo pipefail

python_bin=${PYTHON_BIN:-python}
nsys_bin=${NSYS_BIN:-nsys}
output_dir=${OUTPUT_DIR:-results/dag_stage6_cupti}
gpu_index=${GPU_INDEX:-1}
warmup=${WARMUP:-5}
captures=${CAPTURES:-100}
expected_sm_clock_mhz=${EXPECTED_SM_CLOCK_MHZ:-1500}

mkdir -p "$output_dir"
active_processes=$(nvidia-smi -i "$gpu_index" \
  --query-compute-apps=pid --format=csv,noheader 2>/dev/null | sed '/^[[:space:]]*$/d' || true)
if [[ -n "$active_processes" ]]; then
  echo "refusing Stage-6 capture on busy physical GPU $gpu_index: $active_processes" >&2
  exit 2
fi
actual_clock=$(nvidia-smi -i "$gpu_index" \
  --query-gpu=clocks.current.sm --format=csv,noheader,nounits | tr -d '[:space:]')
if [[ "$actual_clock" != "$expected_sm_clock_mhz" ]]; then
  echo "GPU $gpu_index SM clock is ${actual_clock}MHz, expected ${expected_sm_clock_mhz}MHz" >&2
  exit 3
fi

export CUDA_VISIBLE_DEVICES="$gpu_index"
nvidia-smi -i "$gpu_index" \
  --query-gpu=index,name,uuid,pstate,clocks.current.sm,clocks.current.memory \
  --format=csv,noheader > "$output_dir/gpu-state-before.csv"

for case_name in gemm reduce conv1x1; do
  prefix="$output_dir/$case_name"
  cache_dir="$output_dir/fresh-cache-$case_name"
  if [[ -e "$cache_dir" ]]; then
    echo "fresh cache path already exists: $cache_dir" >&2
    exit 4
  fi
  mkdir -p "$cache_dir"
  export TILELANG_CACHE_DIR="$cache_dir"
  "$nsys_bin" profile \
    --trace=cuda \
    --cuda-event-trace=false \
    --capture-range=cudaProfilerApi \
    --capture-range-end=stop \
    --sample=none \
    --cpuctxsw=none \
    --force-overwrite=true \
    -o "$prefix" \
    "$python_bin" experiments/drivers/dag_stage6_anchor_cupti.py \
      --case "$case_name" \
      --warmup "$warmup" \
      --captures "$captures" \
      --output "$prefix.metadata.json" \
    > "$prefix.stdout" \
    2> "$prefix.stderr"
  "$nsys_bin" stats --report cuda_gpu_kern_sum --format csv \
    "$prefix.nsys-rep" > "$prefix.kernel-summary.csv"
  "$nsys_bin" stats --report cuda_gpu_trace --format csv \
    "$prefix.nsys-rep" > "$prefix.kernel-trace.csv"
done

nvidia-smi -i "$gpu_index" \
  --query-gpu=index,name,uuid,pstate,clocks.current.sm,clocks.current.memory \
  --format=csv,noheader > "$output_dir/gpu-state-after.csv"
