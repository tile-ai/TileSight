#!/usr/bin/env bash
# User-started, scoped NCU collection; no driver/clock/global TileLang changes.
set -euo pipefail
task_root=/home/ang.gao/gemm-attention-cupti-20260911-gaZICq
task_python=/home/ang.gao/miniforge3/envs/tilesight-tl012/bin/python
task_gpu=GPU-a4b256c9-c56a-0ef5-19fa-482196cc3274
cd "$task_root"
if nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | grep -Fxq "$task_gpu"; then
    echo 'GPU 0 is busy; stop without changing anything.'
    exit 1
fi
sudo -v
task_output=$(mktemp -d "$task_root/smem-ncu-XXXXXX")
for task_mode in control max_dynamic_limit max_carveout both; do
    sudo /usr/bin/env CUDA_VISIBLE_DEVICES="$task_gpu" TILELANG_DISABLE_CACHE=1 \
        PATH=/home/ang.gao/miniforge3/envs/tilesight-tl012/bin:/usr/local/cuda/bin:/usr/bin:/bin \
        /usr/local/cuda/bin/ncu --config-file 0 \
        --profile-from-start off --launch-count 1 \
        --clock-control none --cache-control none \
        --section LaunchStats --section Occupancy \
        --export "$task_output/$task_mode" \
        "$task_python" tools/probe_softcap_smem_settings.py \
        --examples tests/fixtures/source_examples/kernels \
        --models artifacts/cta-residency-20260911/formal.json \
        --codegen-identity codegen-inspection/identity.json \
        --mode "$task_mode" --captures 1 --output "$task_output/$task_mode.json"
done
echo "Results: $task_output"
