#!/usr/bin/env bash
set -euo pipefail

python_bin=${PYTHON_BIN:-python}
nsys_bin=${NSYS_BIN:-nsys}
experiment_script=${EXPERIMENT_SCRIPT:-$(dirname "$0")/../drivers/torch_gemm_cupti_control.py}
output_dir=${OUTPUT_DIR:-results/gemm_workload_calibration}
gpu_index=${GPU_INDEX:-0}
m=${M:-8192}
n=${N:-8192}
k=${K:-8192}
warmup=${WARMUP:-5}
iterations=${ITERATIONS:-20}
expected_sm_clock_mhz=${EXPECTED_SM_CLOCK_MHZ:-}

mkdir -p "$output_dir"
active_processes=$(nvidia-smi -i "$gpu_index" \
  --query-compute-apps=pid --format=csv,noheader 2>/dev/null | sed '/^[[:space:]]*$/d' || true)
if [[ -n "$active_processes" ]]; then
  echo "refusing to calibrate on busy physical GPU $gpu_index: $active_processes" >&2
  exit 2
fi
if [[ -n "$expected_sm_clock_mhz" ]]; then
  actual_clock=$(nvidia-smi -i "$gpu_index" \
    --query-gpu=clocks.current.sm --format=csv,noheader,nounits | tr -d '[:space:]')
  if [[ "$actual_clock" != "$expected_sm_clock_mhz" ]]; then
    echo "GPU $gpu_index SM clock is ${actual_clock}MHz, expected ${expected_sm_clock_mhz}MHz" >&2
    exit 3
  fi
fi

export CUDA_VISIBLE_DEVICES="$gpu_index"
prefix="$output_dir/gemm_m${m}_n${n}_k${k}"
nvidia-smi -i "$gpu_index" \
  --query-gpu=index,name,uuid,pstate,clocks.current.sm,clocks.current.memory \
  --format=csv,noheader > "$prefix.gpu-state-before.csv"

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
    --m "$m" --n "$n" --k "$k" \
    --warmup "$warmup" --iterations "$iterations" \
    --metadata-output "$prefix.metadata.json"

"$nsys_bin" stats \
  --report cuda_gpu_kern_sum \
  --format csv \
  "$prefix.nsys-rep" > "$prefix.kernel-summary.csv"

nvidia-smi -i "$gpu_index" \
  --query-gpu=index,name,uuid,pstate,clocks.current.sm,clocks.current.memory \
  --format=csv,noheader > "$prefix.gpu-state-after.csv"
