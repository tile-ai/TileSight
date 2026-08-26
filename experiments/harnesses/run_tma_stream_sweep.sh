#!/usr/bin/env bash
set -euo pipefail

python_bin=${PYTHON_BIN:-python}
nsys_bin=${NSYS_BIN:-nsys}
experiment_script=${EXPERIMENT_SCRIPT:-$(dirname "$0")/../drivers/tilelang_tma_stream_cupti.py}
output_dir=${OUTPUT_DIR:-results/tma_stream_sweep}
gpu_index=${GPU_INDEX:-0}
grid_ctas=${GRID_CTAS:-132}
warmup=${WARMUP:-3}
iterations=${ITERATIONS:-20}
k_iterations_values=${K_ITERATIONS_VALUES:-"16 32 64 128 256 512"}
stream_modes=${STREAM_MODES:-"mixed private"}
consumer_modes=${CONSUMER_MODES:-"minimal"}
require_idle=${REQUIRE_IDLE:-1}
expected_sm_clock_mhz=${EXPECTED_SM_CLOCK_MHZ:-}

mkdir -p "$output_dir"
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES="$gpu_index"

if [[ "$require_idle" == "1" ]]; then
  active_processes=$(nvidia-smi -i "$gpu_index" \
    --query-compute-apps=pid --format=csv,noheader 2>/dev/null | sed '/^[[:space:]]*$/d' || true)
  if [[ -n "$active_processes" ]]; then
    echo "refusing to profile busy physical GPU $gpu_index: $active_processes" >&2
    exit 2
  fi
fi

if [[ -n "$expected_sm_clock_mhz" ]]; then
  actual_clock=$(nvidia-smi -i "$gpu_index" \
    --query-gpu=clocks.current.sm --format=csv,noheader,nounits | tr -d '[:space:]')
  if [[ "$actual_clock" != "$expected_sm_clock_mhz" ]]; then
    echo "GPU $gpu_index SM clock is ${actual_clock}MHz, expected ${expected_sm_clock_mhz}MHz" >&2
    exit 3
  fi
fi

nvidia-smi \
  --query-gpu=index,name,uuid,pstate,clocks.current.sm,clocks.current.memory \
  --format=csv,noheader > "$output_dir/gpu-state-before.csv"

for mode in $stream_modes; do
  for consumer_mode in $consumer_modes; do
    for k_iterations in $k_iterations_values; do
      prefix="$output_dir/${mode}_${consumer_mode}_grid${grid_ctas}_ki${k_iterations}"
    "$nsys_bin" profile \
      --trace=cuda \
      --cuda-event-trace=false \
      --capture-range=cudaProfilerApi \
      --capture-range-end=stop \
      --sample=none \
      --cpuctxsw=none \
      --force-overwrite=true \
      -o "$prefix" \
      "$python_bin" "$experiment_script" \
        --grid-ctas "$grid_ctas" \
        --k-iterations "$k_iterations" \
        --stream-mode "$mode" \
        --consumer-mode "$consumer_mode" \
        --warmup "$warmup" \
        --iterations "$iterations" \
        --metadata-output "$prefix.metadata.json" \
        --kernel-source-output "$prefix.cu"

    "$nsys_bin" stats \
      --report cuda_gpu_kern_sum \
      --format csv \
      "$prefix.nsys-rep" > "$prefix.kernel-summary.csv"
    done
  done
done

nvidia-smi \
  --query-gpu=index,name,uuid,pstate,clocks.current.sm,clocks.current.memory \
  --format=csv,noheader > "$output_dir/gpu-state-after.csv"
