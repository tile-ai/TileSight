#!/usr/bin/env bash
# All A100 runs for fit_a100.py. run_ubench.py skips the FP8 runs, because the A100 has no FP8 tensor instruction.
# calib, supp_cp: the plans of run_ubench.py. The other three: tensor work fed from the L2 (feed), other numbers of warps (warps), and many clocks at the power limit (vf).
# usage: ./sweep_a100.sh OUT_DIR        build/power_ubench must exist, see README.md
set -euo pipefail; cd "$(dirname "$0")"; O=${1:?output directory}; mkdir -p "$O"; rm -f "$O"/{calib,supp_cp,feed,warps,vf}.jsonl
T=A_base,B_sms,C_pattern,D_toggle,E_mix,F_throttle,G_cap
python3 run_ubench.py --gpu "${CUDA_VISIBLE_DEVICES:-0}" --plan calib   --nsm 108 --only $T --no-series --out "$O/calib.jsonl"
python3 run_ubench.py --gpu "${CUDA_VISIBLE_DEVICES:-0}" --plan supp_cp --nsm 108 --only $T --no-series --out "$O/supp_cp.jsonl"
run() { # file tag mode warps mode2 warps2 sms pattern ms skip
  ./build/power_ubench --tag "$2" --mode "$3" --warps "$4" --mode2 "$5" --warps2 "$6" --sms "$7" --pattern "$8" --ms "$9" --skip-ms "${10}" \
    --pre-ms 0 --post-ms 0 --sample-us 5000 --no-series --out "$O/$1.jsonl" > /dev/null 2>&1; sleep .3; }
for s in 27 40 54 72 90 108; do for w in 2 4 8 16; do run feed K_feed mma_f16h_k 16 l2cp $w $s gauss 1800 700; done; done
for s in 27 40 54 72 108; do for w in 4 8; do for p in smallint:3 zero; do run feed K_feed mma_f16h_k 16 l2cp $w $s $p 1800 700; done; done; done
for s in 40 108; do for p in gauss smallint:3; do run feed K_ref mma_f16h_k 16 none 0 $s $p 1800 700; done; done
for s in 40 108; do for w in 4 8 16; do run warps W_mma mma_f16h_k $w none 0 $s gauss 1100 450; done
  for c in "4 4" "8 4" "8 8" "16 4" "16 8"; do set -- $c; run warps W_feed mma_f16h_k $1 l2cp $2 $s gauss 1100 450; done; done
# the HBM is saturated, and more SMs do tensor work at the power limit: the clock falls step by step
for s in 24 30 36 42 48 54 60 66 72 80 90 100 108; do for w in 4 8 16; do run vf VF$w mma_f16h_k $w dramrd 8 $s gauss 1300 600; done; done
