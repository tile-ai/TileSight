#!/usr/bin/env bash
set -euo pipefail

# CUPTI activity sweep for the real TileLang softcap Attention specimen.
# cudaProfilerStart/Stop delimit capture only; all durations come from Nsight
# Systems kernel activity records.  Each launch uses a disjoint Q/K/V slab.
python_bin=${PYTHON_BIN:-python}
nsys_bin=${NSYS_BIN:-nsys}
experiment_script=${EXPERIMENT_SCRIPT:-$(dirname "$0")/analyze_tilelang_softcap_attention_plan.py}
output_dir=${OUTPUT_DIR:-results/softcap_attention_cupti_sweep}
gpu_index=${GPU_INDEX:-0}
batch=${BATCH:-1}
heads=${HEADS:-32}
head_dim=${HEAD_DIM:-128}
sequence_values=${SEQUENCE_VALUES:-"256 512 1024 2048 4096"}
variants=${VARIANTS:-"softcap"}
warmup=${WARMUP:-3}
iterations=${ITERATIONS:-20}
expected_sm_clock_mhz=${EXPECTED_SM_CLOCK_MHZ:-}
tilesight_python_path=${TILESIGHT_PYTHON_PATH:?TILESIGHT_PYTHON_PATH is required}
tensor_throughput_tflops=${TENSOR_THROUGHPUT_TFLOPS:-744.3290966546638}

mkdir -p "$output_dir"
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES="$gpu_index"

active_processes=$(nvidia-smi -i "$gpu_index" \
  --query-compute-apps=pid --format=csv,noheader 2>/dev/null | sed '/^[[:space:]]*$/d' || true)
if [[ -n "$active_processes" ]]; then
  echo "refusing to profile busy physical GPU $gpu_index: $active_processes" >&2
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

nvidia-smi \
  --query-gpu=index,name,uuid,pstate,clocks.current.sm,clocks.current.memory \
  --format=csv,noheader > "$output_dir/gpu-state-before.csv"

for variant in $variants; do
for sequence in $sequence_values; do
  prefix="$output_dir/${variant}_b${batch}_h${heads}_s${sequence}_d${head_dim}"
  if [[ -f "$prefix.nsys-rep" && -f "$prefix.plan.json" ]]; then
    echo "reusing completed capture: $prefix"
  else
    set +e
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
      --tilesight-python-path "$tilesight_python_path" \
      --tensor-throughput-tflops "$tensor_throughput_tflops" \
      --sm-clock-mhz "$expected_sm_clock_mhz" \
      --batch "$batch" \
      --heads "$heads" \
      --seq-q "$sequence" \
      --seq-kv "$sequence" \
      --head-dim "$head_dim" \
      --variant "$variant" \
      --capture-cupti \
      --warmup "$warmup" \
      --captured-iterations "$iterations" \
      --kernel-source-output "$prefix.cu" \
      --output "$prefix.plan.json"
    profile_status=$?
    set -e
    if [[ ! -f "$prefix.nsys-rep" ]]; then
      echo "Nsight report missing after profiler exit $profile_status: $prefix" >&2
      exit "$profile_status"
    fi
    if [[ "$profile_status" -ne 0 ]]; then
      echo "continuing after known TileLang shutdown failure (exit $profile_status): $prefix" >&2
    fi
  fi

  "$nsys_bin" stats \
    --report cuda_gpu_kern_sum \
    --format csv \
    "$prefix.nsys-rep" > "$prefix.kernel-summary.csv"
done
done

nvidia-smi \
  --query-gpu=index,name,uuid,pstate,clocks.current.sm,clocks.current.memory \
  --format=csv,noheader > "$output_dir/gpu-state-after.csv"
