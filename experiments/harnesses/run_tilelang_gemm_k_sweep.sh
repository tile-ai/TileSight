#!/usr/bin/env bash
set -euo pipefail

# Reproducible CUPTI activity sweep for one full H200 wave.  The Python driver
# deliberately uses cudaProfilerStart/Stop only as a capture delimiter; all
# durations below come from Nsight Systems' CUPTI kernel activity records.
python_bin=${PYTHON_BIN:-python}
nsys_bin=${NSYS_BIN:-nsys}
experiment_script=${EXPERIMENT_SCRIPT:-$(dirname "$0")/../drivers/tilelang_gemm_wave_cupti.py}
output_dir=${OUTPUT_DIR:-results/tilelang_gemm_k_sweep}
gpu_index=${GPU_INDEX:-0}
grid_ctas=${GRID_CTAS:-132}
warmup=${WARMUP:-5}
iterations=${ITERATIONS:-20}
flush_mb=${FLUSH_MB:-256}
source_policy=${SOURCE_POLICY:-flush_reuse}
k_values=${K_VALUES:-"1024 2048 4096 8192"}
require_idle=${REQUIRE_IDLE:-1}
expected_sm_clock_mhz=${EXPECTED_SM_CLOCK_MHZ:-}

mkdir -p "$output_dir"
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

if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi \
    --query-gpu=index,name,uuid,pstate,clocks.current.sm,clocks.current.memory \
    --format=csv,noheader > "$output_dir/gpu-state-before.csv"
fi

for k in $k_values; do
  prefix="$output_dir/grid${grid_ctas}_k${k}"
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
      --k "$k" \
      --warmup "$warmup" \
      --iterations "$iterations" \
      --flush-mb "$flush_mb" \
      --source-policy "$source_policy" \
      --metadata-output "$prefix.metadata.json" \
      --kernel-source-output "$prefix.cu"

  "$nsys_bin" stats \
    --report cuda_gpu_kern_sum \
    --format csv \
    "$prefix.nsys-rep" > "$prefix.kernel-summary.csv"
done

if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi \
    --query-gpu=index,name,uuid,pstate,clocks.current.sm,clocks.current.memory \
    --format=csv,noheader > "$output_dir/gpu-state-after.csv"
fi
