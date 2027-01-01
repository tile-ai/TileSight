# Result matrix

- **MAPE**: mean of |predicted - measured| / measured.
- **wMAPE**: sum of |predicted - measured| / sum of measured.
  For vLLM throughput, the weight is also the measured time: batch size / measured throughput.
- **MAE**: mean absolute error of the hit rate, in percentage points (pp).

## Results of the paper

| Paper | Experiment | Metric | Paper | Artifact |
|---|---|---|---:|---:|
| Fig. 4 | GEMM, 703 cases on 4 NVIDIA GPUs | MAPE | 12.35 | 12.35 |
| Fig. 4 | A100 / B200 / B6000 / H200 / MI210 | MAPE | 18.72 / 14.94 / 5.18 / 10.42 / 23.40 | 18.72 / 14.94 / 5.18 / 10.42 / 23.41 |
| Fig. 4 | PipeWeave / NeuSight / Roofline / GenZ | MAPE | 21.97 / 32.95 / 33.85 / 34.89 | 21.97 / 32.95 / 33.85 / 34.89 |
| Fig. 5 | FA3 on H200 / FA4 on B200, 24 shapes each | wMAPE | 15.89 / 9.01 | 15.89 / 9.01 |
| Fig. 6 | L2 hit rate, 1170 cases per GPU: A100 / H200 / B200 / B6000 | MAE (pp) | 1.46 / 0.86 / 1.04 / 0.78 | 1.46 / 0.88 / 1.05 / 0.78 |
| Fig. 7 | Collectives, 152 cases | wMAPE | 12.22 | 12.22 |
| Fig. 8 | Fused kernels, 152 cases | wMAPE | 14.83 | 14.92 |
| Figs. 9, 10 | vLLM, all 228 / NVIDIA 157 cases | wMAPE | 12.94 / 12.98 | 12.94 / 12.98 |
| Figs. 9, 10 | vLLM, 105 cases: TileSight / PipeWeave | wMAPE | 14.12 / 30.68 | 14.13 / 30.68 |

The maximum allowable variation from the paper is 0.1 percentage points.
The difference in Fig. 8 comes from the 20 Ulysses Attention cases on the B200: 14.81 in
the paper, 15.28 in the artifact. The paper used an earlier FA4 model for these cases. It
counted the first loop iteration twice and left out the kernel launch time.
Figs. 11, 12 and Tables 3, 4 are outside the scope of this artifact.

## Refined model

Each cell is MAPE / wMAPE in %. All models in a row use the same measurements.
The refined model runs at a fixed clock (no DVFS) or at the predicted clock (DVFS).
[data.md](data.md) describes the runs.

### Short runs

| Measurement | n | Paper's model | Refined, no DVFS | Refined, DVFS |
|---|---:|---:|---:|---:|
| GEMM, H200 | 161 | 10.35 / 10.88 | 7.35 / 15.57 | 6.19 / 7.38 |
| GEMM, B200 | 178 | 14.94 / 10.85 | 7.65 / 12.44 | 5.76 / 2.75 |
| GEMM, B6000 | 181 | 5.18 / 7.11 | 5.62 / 7.41 | 4.62 / 2.52 |
| GEMM, A100 | 181 | 28.26 / 27.31 | 4.23 / 7.91 | 8.19 / 11.33 |
| GEMM, MI210 | 215 | 23.41 / 21.94 | 17.48 / 8.77 | 17.79 / 10.81 |
| FA3, H200 | 132 | 7.25 / 5.25 | 9.56 / 15.63 | 6.80 / 6.88 |
| FA4, B200 | 132 | 8.19 / 8.48 | 6.98 / 9.71 | 4.87 / 4.06 |
| AG+GEMM, H200, 25 iterations | 28 | 16.91 / 18.96 | 10.41 / 15.01 | 5.87 / 5.19 |
| AG+GEMM, B200, 25 iterations | 28 | 11.51 / 14.05 | 12.29 / 18.93 | 5.49 / 5.73 |
| GEMM+RS, H200, 25 iterations | 28 | 12.67 / 12.34 | 11.91 / 13.69 | 8.79 / 7.79 |
| GEMM+RS, B200, 25 iterations | 28 | 16.11 / 21.84 | 13.13 / 10.71 | 11.20 / 6.32 |
| Ulysses, H200, 25 iterations | 20 | 32.84 / 39.81 | 13.21 / 24.90 | 9.32 / 15.94 |
| Ulysses, B200, 25 iterations | 20 | 8.15 / 12.23 | 9.62 / 15.38 | 5.16 / 2.96 |
| Fused kernels, 25 iterations | 152 | 15.93 / 25.76 | 11.80 / 19.35 | 7.68 / 9.64 |
| Collectives, 25 iterations | 152 | 14.81 / 11.82 | 7.50 / 1.69 | same |
| All distributed kernels, 25 iterations | 304 | 15.37 / 17.56 | 9.65 / 8.96 | 7.59 / 4.96 |

The A100 rows use new measurements ([data.md](data.md)). The MI210 returns to its
rated power within a few milliseconds, so both of its rows use the sustained clock.

### Sustained runs

| Measurement | n | Paper's model | Refined, no DVFS | Refined, DVFS |
|---|---:|---:|---:|---:|
| GEMM, H200 | 161 | 16.20 / 23.91 | 20.22 / 28.01 | 5.28 / 5.34 |
| GEMM, B200 | 178 | 26.94 / 35.26 | 25.60 / 37.71 | 5.36 / 4.65 |
| GEMM, B6000 | 181 | 4.43 / 3.79 | 4.51 / 4.09 | 5.36 / 3.72 |
| GEMM, A100 | 181 | 15.25 / 9.94 | 14.14 / 21.88 | 8.32 / 8.65 |
| GEMM, MI210 | 215 | 23.98 / 22.27 | 18.45 / 9.03 | 16.79 / 10.26 |
| FA3, H200 | 132 | 6.31 / 7.62 | 12.16 / 18.82 | 4.66 / 3.99 |
| FA4, B200 | 132 | 8.30 / 10.31 | 12.29 / 19.16 | 3.92 / 2.60 |
| FA4, 108 shapes not in Fig. 5 | 108 | 8.65 / 10.47 | 12.32 / 19.32 | 4.28 / 2.64 |
| FA4, head dimension 128 | 81 | 7.33 / 8.81 | 17.15 / 23.43 | 4.07 / 2.35 |
| FA4, head dimension 64 | 51 | 9.84 / 14.74 | 4.57 / 6.55 | 3.69 / 3.36 |
| AG+GEMM, H200, 4 s | 28 | 8.13 / 8.81 | 17.20 / 22.51 | 6.57 / 7.01 |
| AG+GEMM, B200, 4 s | 28 | 18.99 / 25.56 | 20.04 / 29.74 | 7.32 / 8.11 |
| GEMM+RS, H200, 4 s | 28 | 9.42 / 7.53 | 16.03 / 20.45 | 8.96 / 8.26 |
| GEMM+RS, B200, 4 s | 28 | 19.09 / 27.08 | 16.35 / 16.60 | 12.46 / 6.67 |
| Ulysses, H200, 4 s | 20 | 30.83 / 35.83 | 14.57 / 27.06 | 8.21 / 14.04 |
| Ulysses, B200, 4 s | 20 | 10.85 / 14.87 | 12.26 / 17.94 | 9.08 / 3.20 |
| Fused kernels, 4 s | 152 | 15.73 / 23.38 | 16.36 / 23.74 | 8.78 / 9.39 |
| Collectives, 4 s | 152 | 16.40 / 11.72 | 9.85 / 1.64 | same |
| All distributed kernels, 4 s | 304 | 16.06 / 16.69 | 13.11 / 11.05 | 9.32 / 4.94 |

### Runs with an L2 flush before every launch

The flush and the attention kernel alternate without idle time, so the GPU is never
idle. The DVFS column uses the clock of a sustained run.

| Measurement | n | Paper's model | Refined, no DVFS | Refined, DVFS |
|---|---:|---:|---:|---:|
| FA3, H200 | 132 | 7.82 / 7.02 | 11.28 / 18.05 | 6.75 / 4.26 |
| FA4, B200 | 132 | 9.81 / 8.50 | 9.98 / 15.93 | 5.69 / 2.78 |
| FA4, B200, 24 measurements of Fig. 5 | 24 | 12.58 / 9.01 | 16.76 / 15.43 | 12.65 / 12.07 |

### Baselines, sustained runs

| Figure | Experiment | Metric | Baselines |
|---|---|---|---|
| Fig. 4 | GEMM on H200, B200, B6000, A100, 701 cases | MAPE | PipeWeave 24.60, NeuSight 30.26, Roofline 40.09, GenZ 41.15 |
| Fig. 5 | FA3 on H200, 132 shapes | wMAPE | PipeWeave 17.82, Roofline 35.74, GenZ 35.70 |
| Fig. 7 | Collectives, 152 cases, 25 iterations | wMAPE | GenZ 20.24, PipeWeave 66.19 |

PipeWeave supports 112 of the 152 collective cases.

## Schedule pruning

All-gather + GEMM on four or eight GPUs. The model keeps 5% of the configurations of a
search space, at least two. The loss is the slowdown of the best kept configuration
against the best measured one, in %, averaged over the spaces. TK is ThunderKittens, TD
is Triton-distributed, and NCCL runs an all-gather before the GEMM kernel of TD. The
development spaces were used to build the model.

| Search spaces | n | Configurations | Kept | Loss | Worst | Random choice |
|---|---:|---:|---:|---:|---:|---:|
| H200, TK, 8 GPUs | 24 | 2100 | 106 | 0.91 | 7.53 | 10.45 |
| H200, TK, 4 GPUs | 12 | 720 | 36 | 3.17 | 13.80 | 17.41 |
| H200, TD, 8 GPUs | 24 | 432 | 48 | 3.56 | 19.53 | 10.88 |
| H200, NCCL, 8 GPUs | 24 | 432 | 48 | 0.86 | 6.33 | 12.80 |
| B200, TK, 8 GPUs | 24 | 2100 | 106 | 0.59 | 3.09 | 7.59 |
| B200, TK, 4 GPUs | 12 | 720 | 36 | 4.47 | 15.33 | 15.71 |
| B200, TD, 8 GPUs | 24 | 432 | 48 | 1.05 | 10.53 | 16.76 |
| B200, NCCL, 8 GPUs | 24 | 432 | 48 | 0.13 | 0.79 | 20.25 |
| all test spaces | 168 | 7368 | 476 | 1.56 | 19.53 | 13.61 |
| development spaces | 22 | 1478 | 90 | 0.63 | 5.89 | 18.23 |

## Stream-K kernels

Fig. 4 leaves these kernels out. Stream-K splits the last tiles of a GEMM between SMs, so that fewer SMs are idle at the end.
`python examples/stream_k.py` models this schedule on top of the `paper` model. The table has the cases that CUTLASS really splits
(MAPE / wMAPE, %). "Whole tiles" is the same model without the split.

| GPU | n | Whole tiles | Stream-K model |
|---|---:|---:|---:|
| H200 | 69 | 21.7 / 9.2 | 9.4 / 9.0 |
| B200 | 73 | 10.7 / 11.7 | 9.9 / 12.9 |
| B6000 | 175 | 52.4 / 9.5 | 6.9 / 5.5 |
