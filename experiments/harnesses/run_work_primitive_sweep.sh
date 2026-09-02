#!/usr/bin/env bash
set -euo pipefail

python_bin=${PYTHON_BIN:-python}
nsys_bin=${NSYS_BIN:-nsys}
driver=${EXPERIMENT_SCRIPT:-$(dirname "$0")/../drivers/tilelang_work_primitive_cupti.py}
output_root=${OUTPUT_DIR:-results/work_primitive_sweep}
gpu_index=${GPU_INDEX:-0}
grid_ctas=${GRID_CTAS:-132}
threads=${THREADS:-128}
warmup=${WARMUP:-3}
iterations=${ITERATIONS:-20}
counts=${CHAIN_ITERATIONS_VALUES:-"4 8 16 32 64 128"}
counts=${counts//,/ }
expected_clock=${EXPECTED_SM_CLOCK_MHZ:-1500}
modes=${MODES:-"arithmetic compare_conversion exp2_chain tanh_chain exp_chain log_chain log2_chain sqrt_chain rsqrt_chain sin_chain cos_chain reduce_sum reduce_max"}
modes=${modes//,/ }

export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES="$gpu_index"
active=$(nvidia-smi -i "$gpu_index" --query-compute-apps=pid --format=csv,noheader 2>/dev/null | sed '/^[[:space:]]*$/d' || true)
if [[ -n "$active" ]]; then
  echo "refusing to profile busy physical GPU $gpu_index: $active" >&2
  exit 2
fi
actual_clock=$(nvidia-smi -i "$gpu_index" --query-gpu=clocks.current.sm --format=csv,noheader,nounits | tr -d '[:space:]')
if [[ "$actual_clock" != "$expected_clock" ]]; then
  echo "GPU $gpu_index SM clock is ${actual_clock}MHz, expected ${expected_clock}MHz" >&2
  exit 3
fi

for mode in $modes; do
  rows=${ROWS:-64}
  columns=${COLUMNS:-128}
  if [[ "$mode" == "global_fragment_stream" || "$mode" == "shared_fragment_stream" ]]; then
    rows=${STREAM_ROWS:-64}
    columns=${STREAM_COLUMNS:-128}
  fi
  if [[ "$mode" == "reduce_sum" && "${REDUCE_SUM_SHAPE:-}" == "8x1024" ]]; then
    rows=8
    columns=1024
  fi
  output_dir="$output_root/${mode}-${rows}x${columns}"
  mkdir -p "$output_dir"
  nvidia-smi --query-gpu=index,name,uuid,pstate,clocks.current.sm,clocks.current.memory --format=csv,noheader > "$output_dir/gpu-state-before.csv"
  for count in $counts; do
    prefix="$output_dir/chain${count}"
    "$nsys_bin" profile \
      --trace=cuda \
      --cuda-event-trace=false \
      --capture-range=cudaProfilerApi \
      --capture-range-end=stop \
      --sample=none \
      --cpuctxsw=none \
      --force-overwrite=true \
      -o "$prefix" \
      "$python_bin" "$driver" \
        --mode "$mode" \
        --grid-ctas "$grid_ctas" \
        --chain-iterations "$count" \
        --rows "$rows" \
        --columns "$columns" \
        --threads "$threads" \
        --warmup "$warmup" \
        --iterations "$iterations" \
        --metadata-output "$prefix.metadata.json" \
        --kernel-source-output "$prefix.cu"
    "$nsys_bin" stats --report cuda_gpu_kern_sum --format csv "$prefix.nsys-rep" > "$prefix.kernel-summary.csv"
  done
  nvidia-smi --query-gpu=index,name,uuid,pstate,clocks.current.sm,clocks.current.memory --format=csv,noheader > "$output_dir/gpu-state-after.csv"
done
