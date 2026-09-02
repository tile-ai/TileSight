#!/usr/bin/env bash
set -euo pipefail

python_bin=${PYTHON_BIN:-python}
nsys_bin=${NSYS_BIN:-nsys}
experiment_script=${EXPERIMENT_SCRIPT:-$(dirname "$0")/../drivers/tilelang_wgmma_chain_cupti.py}
output_dir=${OUTPUT_DIR:-results/wgmma_chain_sweep}
gpu_index=${GPU_INDEX:-0}
grid_ctas=${GRID_CTAS:-132}
block_m=${BLOCK_M:-128}
block_n=${BLOCK_N:-128}
block_k=${BLOCK_K:-32}
threads=${THREADS:-128}
operand_mode=${OPERAND_MODE:-shared_shared}
transpose_a=${TRANSPOSE_A:-0}
transpose_b=${TRANSPOSE_B:-1}
warmup=${WARMUP:-3}
iterations=${ITERATIONS:-20}
macro_iterations_values=${MACRO_ITERATIONS_VALUES:-"8 16 32 64 128 256"}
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

for macro_iterations in $macro_iterations_values; do
  prefix="$output_dir/grid${grid_ctas}_mi${macro_iterations}"
  transpose_args=()
  if [[ "$transpose_a" == "1" ]]; then
    transpose_args+=(--transpose-a)
  fi
  if [[ "$transpose_b" == "0" ]]; then
    transpose_args+=(--no-transpose-b)
  fi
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
      --macro-iterations "$macro_iterations" \
      --threads "$threads" \
      --block-m "$block_m" \
      --block-n "$block_n" \
      --block-k "$block_k" \
      --operand-mode "$operand_mode" \
      "${transpose_args[@]}" \
      --warmup "$warmup" \
      --iterations "$iterations" \
      --metadata-output "$prefix.metadata.json" \
      --kernel-source-output "$prefix.cu"

  "$nsys_bin" stats \
    --report cuda_gpu_kern_sum \
    --format csv \
    "$prefix.nsys-rep" > "$prefix.kernel-summary.csv"
done

nvidia-smi \
  --query-gpu=index,name,uuid,pstate,clocks.current.sm,clocks.current.memory \
  --format=csv,noheader > "$output_dir/gpu-state-after.csv"
