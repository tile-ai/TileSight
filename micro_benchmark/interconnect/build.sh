#!/usr/bin/env bash
# build.sh {H100|B200} : build the three ThunderKittens probes into build/. H100 is the ThunderKittens name of the sm_90a target (use it for the H200).
# TK_ROOT = a ThunderKittens checkout (we used commit 4b0aa30d). Needs nvcc and a Python with PyTorch.
set -euo pipefail; cd "$(dirname "$0")"
: "${TK_ROOT:?set TK_ROOT to a ThunderKittens checkout}"; export GPU=${1:?H100 or B200}
ag=$TK_ROOT/kernels/parallel/ag_gemm/ag_gemm_$([ "$GPU" = B200 ] && echo b200 || echo h100).cu; [ -f "$ag" ] || ag=$TK_ROOT/kernels/parallel/ag_gemm/ag_gemm.cu
for p in link multicast nvls; do
  d=build/$p; mkdir -p "$d"; n=2; [ $p = nvls ] && n=8
  case $p in
    multicast) # the all-gather of the fused AG+GEMM kernel: two GPUs, and the compute blocks return at once
      # TK uses comp_sm(G) on Hopper and comp_sm(g) on Blackwell.
      call='^[[:space:]]*comp_sm\([gG]\);[[:space:]]*$'
      [[ $(grep -Ec "$call" "$ag") -eq 1 ]] || { echo "unexpected compute call in $ag"; exit 1; }
      sed -E "s/NUM_DEVICES = 8;/NUM_DEVICES = 2;/; s/$call/        return;/" "$ag" > "$d/k.cu"
      grep -q 'NUM_DEVICES = 2;' "$d/k.cu" && ! grep -Eq "$call" "$d/k.cu" || { echo "unexpected ag_gemm source: $ag"; exit 1; } ;;
    *) cp "${p}_probe.cu" "$d/k.cu" ;;
  esac
  printf 'SRC := k.cu\nOUT := _C.so\nCMD := true\nCONFIG := pytorch\nNVCCFLAGS := -DNDEV=%s\ninclude %s/kernels/common.mk\n' $n "$TK_ROOT" > "$d/Makefile"
  make -B -C "$d" > "$d/build.log" 2>&1 || { tail -20 "$d/build.log"; exit 1; }; echo "built $d/_C.so"
done
