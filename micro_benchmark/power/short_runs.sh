#!/usr/bin/env bash
# short_runs.sh {a100|h200|b200|b6000} {smoke|step|burst|strobe|all} : one GPU, no root, no hardware counters. Results: out_<gpu>/*.jsonl
set -euo pipefail; cd "$(dirname "$0")"
GPU=$1; PART=${2:-all}; O=out_$GPU; mkdir -p "$O"
case $GPU in
  b6000) ARCH=sm_120a; HEAVY="--mode mma_f16h --warps 16 --mode2 l2rd --warps2 8";   DRAM="--mode mma_f16h --warps 16 --mode2 dramrd --warps2 8";   TENSOR="--mode mma_f16h --warps 16";;
  a100)  ARCH=sm_80;   HEAVY="--mode mma_f16h --warps 16 --mode2 l2rd --warps2 8";   DRAM="--mode mma_f16h --warps 16 --mode2 dramrd --warps2 8";   TENSOR="--mode mma_f16h --warps 16";;
  h200)  ARCH=sm_90a;  HEAVY="--mode wgmma_f16 --warps 8 --mode2 l2rd --warps2 4";   DRAM="--mode wgmma_f16 --warps 8 --mode2 dramrd --warps2 4";   TENSOR="--mode wgmma_f16 --warps 8";;
  b200)  ARCH=sm_100a; HEAVY="--mode tcgen05_f16 --warps 4 --mode2 l2rd --warps2 8"; DRAM="--mode tcgen05_f16 --warps 4 --mode2 dramrd --warps2 8"; TENSOR="--mode tcgen05_f16 --warps 4";;
  *) echo "unknown GPU"; exit 1;;
esac
HEAVY=${HEAVY_OVERRIDE:-$HEAVY}
[ -x ubench_$GPU ] && [ ubench_$GPU -nt power_ubench.cu ] || nvcc -O3 -std=c++17 -arch=$ARCH power_ubench.cu -o ubench_$GPU -lnvidia-ml -lpthread
U="./ubench_$GPU --pattern gauss --sample-us 5000"
info(){ nvidia-smi --query-gpu=name,uuid,driver_version,power.limit,power.draw.instant,clocks.sm,clocks.max.sm,temperature.gpu --format=csv >> "$O/info.txt"; nvidia-smi -q -d POWER,CLOCK,PERFORMANCE >> "$O/info.txt" 2>&1 || true; }
warm(){ $U $HEAVY --ms 4000 --skip-ms 2000 --pre-ms 200 --post-ms 50 --tag warm --out "$O/$1.jsonl" 2>&1 | tail -1; }
smoke(){ info; rm -f "$O/smoke.jsonl"; for n in "heavy|$HEAVY" "dram|$DRAM" "tensor|$TENSOR"; do $U ${n#*|} --ms 1500 --skip-ms 800 --pre-ms 1000 --tag ${n%%|*} --out "$O/smoke.jsonl" 2>&1 | tail -1; done; }
# from idle to full load, at several power levels
step(){ rm -f "$O/step.jsonl"; for r in 1 2 3; do for n in "heavy|$HEAVY" "dram|$DRAM" "tensor|$TENSOR"; do $U ${n#*|} --ms 1000 --skip-ms 600 --pre-ms 1500 --post-ms 50 --tag ${n%%|*}_$r --out "$O/step.jsonl" >/dev/null 2>&1; done; done; }
# the same duty cycle with short and with long bursts
burst(){ rm -f "$O/burst.jsonl"; warm burst; for c in "30 0" "30 3" "30 6" "30 12" "30 20" "10 4" "60 20" "100 33" "300 100" "300 400"; do set -- $c; n=$((3000/($1+$2))); [ $n -lt 4 ] && n=4
  $U $HEAVY --ms $1 --gap-ms $2 --bursts $n --skip-ms 0 --pre-ms 300 --post-ms 100 --tag on$1_off$2 --out "$O/burst.jsonl" >/dev/null 2>&1; done; }
# the same burst many times: NVML power readings, sorted by their time after the burst start, trace the power curve
strobe(){ rm -f "$O/strobe.jsonl"; warm strobe; for c in "heavy|$HEAVY" "dram|$DRAM" "tensor|$TENSOR"; do $U ${c#*|} --ms 250 --gap-ms 287 --bursts ${BURSTS:-30} --skip-ms 0 --pre-ms 300 --post-ms 50 --tag ${c%%|*} --out "$O/strobe.jsonl" >/dev/null 2>&1; done; }
if [ "$PART" = all ]; then smoke; step; burst; strobe; else $PART; fi
python3 short_runs.py "$O" | tee "$O/report.txt"
