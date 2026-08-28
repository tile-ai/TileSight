#!/usr/bin/env bash
set -eo pipefail

source "$HOME/miniforge3/etc/profile.d/conda.sh"
conda activate tilesight-tl012
set -u
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-1}"

workspace="${TILEOPS_SCAN_WORKSPACE:-/home/ang.gao/workspace/tileops-gemm-entry-20260827}"
export PYTHONPATH="$workspace/adapter/src:$workspace/tileops/src:$workspace/tilesight:${PYTHONPATH:-}"
cd "$workspace/adapter"

output_dir="$workspace/operator-scan/second-batch/cupti"
mkdir -p "$output_dir"
for case_name in rms_norm softmax conv2d_1x1 dropout fft_c2c; do
    echo "RUN:$case_name"
    nsys profile \
        --trace=cuda \
        --cuda-event-trace=false \
        --capture-range=cudaProfilerApi \
        --capture-range-end=stop \
        --sample=none \
        --cpuctxsw=none \
        --force-overwrite=true \
        -o "$output_dir/$case_name" \
        python experiments/drivers/tileops_second_batch_cupti.py \
            --case "$case_name" \
            --warmup 5 \
            --captures 20 \
            --output "$output_dir/$case_name-metadata.json" \
        > "$output_dir/$case_name.stdout" \
        2> "$output_dir/$case_name.stderr"
    nsys stats \
        --report cuda_gpu_kern_sum \
        --format csv \
        "$output_dir/$case_name.nsys-rep" \
        > "$output_dir/$case_name-kernels.csv"
done
