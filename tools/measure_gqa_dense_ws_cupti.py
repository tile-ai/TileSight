"""Measure the pinned source-model GQA case; no adapter/model modifications.

Run under nsys --capture-range=cudaProfilerApi. Compilation and sampled
correctness checks are outside the captured interval. No CUDA event timing.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tileops-root', type=Path, required=True)
    parser.add_argument('--length', type=int, required=True)
    parser.add_argument('--softcap', type=float, default=0)
    parser.add_argument('--policy', choices=('rotating', 'same_address'), default='rotating')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--captures', type=int, default=20)
    args = parser.parse_args()
    os.environ['TILELANG_DISABLE_CACHE'] = '1'
    sys.path.insert(0, str(args.tileops_root / 'src'))
    import torch
    import tilelang
    from tileops.kernels.attention.gqa_dense import GQADenseWsKernel, _gqa_dense_ws_kernel

    source = args.tileops_root / 'src/tileops/kernels/attention/gqa_dense.py'
    source_hash = hashlib.sha256(source.read_bytes()).hexdigest()
    if source_hash != '1bba989b38058510e60cb431c89d74281a9ca6763796e6a82a9a90a72c956c54':
        raise ValueError('kernel differs from frozen source-model source')
    specialization = dict(B=1, H=16, Hkv=4, D=64, is_causal=False,
                          sm_scale=0.125, softcap=args.softcap, dtype='float16')
    prim = _gqa_dense_ws_kernel.__wrapped__.get_tir(**specialization)
    tir = prim.script()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.with_suffix('.tir.txt').write_text(tir)
    device_id = os.environ['CUDA_VISIBLE_DEVICES']

    def device():
        return subprocess.check_output([
            'nvidia-smi', '-i', device_id,
            '--query-gpu=uuid,name,clocks.sm,clocks.mem,temperature.gpu,power.draw,utilization.gpu',
            '--format=csv'], text=True).strip()

    torch.manual_seed(20260910)
    kernel = GQADenseWsKernel(1, 16, 4, args.length, args.length, 64,
                             False, torch.float16, sm_scale=.125, softcap=args.softcap)
    q = torch.randn((1, args.length, 16, 64), device='cuda', dtype=torch.float16)
    k = torch.randn((1, args.length, 4, 64), device='cuda', dtype=torch.float16)
    v = torch.randn_like(k)
    actual = kernel(q, k, v)
    # Independent FP32 reference over selected rows, all heads, all K/V columns.
    rows = sorted({0, 1, 63, 64, 127, 128, args.length // 2, args.length - 2, args.length - 1})
    qref = q[:, rows].permute(0, 2, 1, 3).float()
    kref = k.repeat_interleave(4, dim=2).permute(0, 2, 3, 1).float()
    scores = (qref @ kref) * .125
    if args.softcap:
        scores = args.softcap * torch.tanh(scores / args.softcap)
    ref = (scores.softmax(-1) @ v.repeat_interleave(4, dim=2).permute(0, 2, 1, 3).float()).permute(0, 2, 1, 3)
    sampled = actual[:, rows].float()
    torch.testing.assert_close(sampled, ref, rtol=.01, atol=.001)
    correctness = dict(passed=True, scope='selected Q rows, all heads and K/V columns',
                       rows=rows, rtol=.01, atol=.001,
                       max_abs_error=(sampled-ref).abs().max().item())
    del ref, sampled, scores, qref, kref
    # Ordinary JIT entry; CUPTI measures only the resulting device kernel.
    jit = kernel.kernel
    pools = [(q, k, v)]
    if args.policy == 'rotating':
        pools += [(q.clone(), k.clone(), v.clone())
                  for _ in range(args.captures)]
    launch = jit
    warmup = 10
    for _ in range(warmup):
        launch(*pools[0])
    torch.cuda.synchronize()
    properties = torch.cuda.get_device_properties(0)
    record = dict(
        schema_version='gqa-dense-ws-cupti/v1', kernel_class='GQADenseWsKernel',
        tileops_revision='7435f7411ec797075a9f08c3b6d08f41feb01071',
        source_sha256=source_hash, tir_sha256=hashlib.sha256(tir.encode()).hexdigest(),
        specialization=specialization, input_values=dict(seq_len_q=args.length, seq_len_kv=args.length),
        python=sys.version, torch=torch.__version__, torch_cuda=torch.version.cuda,
        tilelang=tilelang.__version__, tilelang_file=tilelang.__file__,
        gpu_name=properties.name, gpu_sm_count=properties.multi_processor_count,
        measurement=dict(timing_source='CUPTI Activity end-start via Nsight Systems',
                         cuda_events=False, captures=args.captures, warmup=warmup,
                         policy=args.policy, l2_flush=False, seed=20260910,
                         fresh_compile=True, output_preallocated=False,
                         entry='GQADenseWsKernel.kernel.__call__',
                         input_addresses=[[t.data_ptr() for t in pool] for pool in pools]),
        correctness=correctness, device_before=device(),
    )
    torch.cuda.cudart().cudaProfilerStart()
    outputs = []
    for i in range(args.captures):
        outputs.append(launch(*(pools[i+1] if args.policy == 'rotating' else pools[0])))
    torch.cuda.synchronize()
    torch.cuda.cudart().cudaProfilerStop()
    record['device_after'] = device()
    args.output.write_text(json.dumps(record, indent=2) + '\n')
    print(json.dumps(dict(length=args.length, softcap=args.softcap,
                          policy=args.policy, correctness=correctness)), flush=True)


if __name__ == '__main__':
    main()
