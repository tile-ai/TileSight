# GQA Tensor Core 利用率：101 H200 NVL 实测

日期：2026-09-11。只新增实验记录，未修改 kernel、adapter 或 TileSight。

## 结果

| 独立进程 | Tensor active % | Tensor elapsed % | SM active % | NCU kernel 时间 µs | NCU 平均 SM 时钟 GHz |
|---|---:|---:|---:|---:|---:|
| 1 | 48.179147 | 46.319960 | 96.141096 | 691.552 | 1.587132 |
| 2 | 48.174553 | 46.347127 | 96.206657 | 689.312 | 1.591356 |
| 3 | 48.140861 | 46.291305 | 96.158033 | 691.424 | 1.588408 |

三轮一致显示约 48.2% Tensor active，并非模型中约 68.7% 的单 CTA 稳态 tensor service 占比。
后者由吞吐表服务时间 / 候选周期计算，不是硬件计数器；不能仅因数字相近就宣称验证通过，
也不能由本次整 kernel 利用率唯一归因到某一个 softmax phase。

NCU LaunchStats/Occupancy 三轮均报告 registers limit=1 CTA/SM、shared limit=1 CTA/SM，
168 registers/thread；理论最多12活跃 warps（18.75%），achieved warp occupancy 约14.02%。
这些是 NCU 的实际 launch 资源报告与计数器，不回填源层模型；理论资源限制也不等同每时刻实测驻留 CTA 数。
尤其 shared limit 应结合本次 shared-memory 配置理解，不能仅凭 H200 标称最大共享容量重新解释它。

## 测例身份与条件

- 101：`ang.gao@192.168.80.101`，本地 `tileops_ed25519`；NCU 计数器权限开放。
- 物理 GPU 2，H200 NVL，UUID `GPU-22a6a96e-63d9-b348-e2db-ff3e4813a989`，132 SM。
- 使用 `/usr/local/cuda/bin/ncu` 2025.3.0.0；默认 `/usr/bin/ncu` 2021.3.1 不用于本次测量。
- TileOps 固定 `7435f7411ec797075a9f08c3b6d08f41feb01071`，源码由本地 git archive 中转，未改服务器旧 checkout。
- `GQADenseWsKernel`，B1/Hq16/Hkv4/Sq=Skv=8192/D64/FP16、非 causal、softcap=0、sm_scale=0.125。
- grid `(64,16,1)`，block `(384,1,1)`；每次只捕获一个 `main_kernel`，NCU 均只需要1 pass。
- 源码 SHA256：`1bba989b38058510e60cb431c89d74281a9ca6763796e6a82a9a90a72c956c54`。
- TIR SHA256：`b7c85cfba657ae579fec78807b59d62c786b46835298cfc9351acc8f64ed2474`；与模型及183原CUPTI记录完全相同。
- Python 环境 `anaconda3/envs/tilesight_tilelang`，TileLang0.1.12、Torch2.9.1+cu128，CUDA编译器来自 `/usr/local/cuda`。
- 复用 `tools/measure_gqa_dense_ws_cupti.py` 的输入、正确性检查和捕获区间；captures=1，10次预热，随后使用新地址组。
- 编译缓存关闭；随机种子20260910。独立FP32抽样检查三轮全部通过，最大绝对误差约3.36e-5。
- `--clock-control none --cache-control none`，不修改锁频、不清空L2。NCU 提示时钟/缓存未受其控制，原样保留该条件。
- 前后 nvidia-smi 均观测1785MHz，NCU在kernel区间平均SM时钟约1.59GHz；两者不是同一时间窗口，不互相替代。
- 101是NVL且频率/软件环境不同于183，不能用本次NCU时间替换183的731.61µs CUPTI结果。
- 183全仓CUPTI测试独立运行，未停止或修改。

## 指标与证据

Tensor 指标：`sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_active` 和
`sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed`；SM活跃度为
`sm__cycles_active.avg.pct_of_peak_sustained_elapsed`。active 和 elapsed 的分母不同。

完整文件位于 `artifacts/gqa-ncu-101-20260911/`：三个 `.ncu-rep`、逐指标 raw CSV、driver JSON/TIR、
带哈希和参数的 `summary.json`。每份 CSV 的首数据行是单位，第二数据行才是目标 kernel 的结果。
远端：`/home/ang.gao/codex_runs/gqa-ncu-20260911-4lIlgP`。

注意复用的 driver JSON 中 `measurement.timing_source` 沿用原脚本的 Nsight Systems/CUPTI 描述。
本实验实际采集器是 NCU，权威工具身份由本文件、summary.json 和 `.ncu-rep` 指定；没有伪造新的 CUPTI Activity 样本。

采集公共选项：`--profile-from-start off --launch-count 1 --clock-control none --cache-control none
--section LaunchStats --section Occupancy`；通过 `cudaProfilerStart/Stop` 排除编译、准备和预热。
指定六项指标：上述两项Tensor、SM active、`sm__cycles_elapsed.avg.per_second`、
`gpu__time_duration.sum`、`sm__warps_active.avg.pct_of_peak_sustained_active`。
导出：`ncu --import <report.ncu-rep> --csv --page raw`。

## 官方 FA3 同机对照

使用官方 `Dao-AILab/flash-attention` 的 Hopper 实现，固定 revision
`2e53092aa70fccd3f04013a01a52dc20c619e62b`，CUTLASS 固定
`7127592069c2fe01b041e174ba4345ef9b279671`。这不是 FA2，也没有使用 PyTorch attention fallback。
源码和依赖通过本地中转；在独立目录使用 CUDA 12.8.61、Torch 2.9.1+cu128 编译。
未修改 kernel 源码，仅通过官方 build flags 排除当前测例不需要的 dtype、head dimension、backward 等实例。

FA3 与上述 TileLang 使用相同输入形状、FP16、随机种子、scale、noncausal 设置、预热次数和换地址策略。
FA3 使用官方默认 num_splits=1、pack_gqa 自动选择；执行符号确认是 SM90、192×192×64、
SS PV、StaticPersistentTileScheduler、pack_gqa=false。NCU 捕获 grid=132、block=512。
TileLang 则为 CTA tile=128×128、RS PV、grid=1024、block=384。这是同一计算的不同实现，不是同一个 tile 配置。

| FA3 独立进程 | Tensor active % | Tensor elapsed % | SM active % | NCU kernel 时间 µs | NCU 平均 SM 时钟 GHz |
|---|---:|---:|---:|---:|---:|
| 1 | 62.265885 | 52.582577 | 84.448454 | 608.640 | 1.613478 |
| 2 | 62.303900 | 52.627422 | 84.468905 | 608.736 | 1.611849 |
| 3 | 62.245629 | 52.629828 | 84.551846 | 608.288 | 1.612962 |

三个独立进程均通过相同的抽样正确性验证，最大绝对误差 3.15e-5；NCU 每轮目标 attention kernel 为 1 pass。
FA3 使用 `--kernel-name-base demangled --kernel-name regex:.*FlashAttnFwdSm90.*`，
报告的是 attention 主 kernel，不把可能的初始化辅助操作或 CPU API 时间算进去。

### 可以得出的结论

- FA3 的 Tensor active 约 62.3%，TileLang 约 48.2%；采用 elapsed 分母时分别约 52.6% 和 46.3%。
- 三轮 kernel 时间中位数：FA3 608.640 µs，TileLang 691.424 µs；FA3 时间减少约 12.0%，速度约为 1.136 倍。
- 当前 TileLang 实现确有可优化空间，但差距并不是两倍。FA3 的 tile、PV 形式、线程配置和 persistent 调度都不同，不能归结为 TileLang 语言本身效率低。
- FA3 的 SM active 约 84.5%，低于 TileLang 约 96.2%。因此 TC active 的提升不能直接当作整 kernel 加速比例；尾部及工作分布需要与 active/elapsed 分母一起考虑。本次指标不能唯一确定其原因。
- 两组 NCU 平均频率约 1.61/1.59 GHz，并非严格同频；本次是同 GPU、相同控制策略的对照，不把全部 12% 时间差归因于流水。
- 这支持作者所说的模型偏向理想性能，但**不证明当前 adapter 的所有模型假设都正确或预测值一定可达**。
  此前约 339.49 µs 的 DAG 结果使用原 H200 模型上下文，不是针对本次 101 实测频率重新绑定的结果；
  不能直接给出严格的同条件误差。FA3 此次实测也不构成该数值已可达的证据。
- 模型 68.7% 是单 CTA 稳态服务时间比例，与 NCU Tensor active 不同定义，不能作为计数器数值直接验收。

### 复现材料

同一 artifacts 目录新增 `measure_fa3_ncu.py`、`FA3-BUILD.md`、`fa3-build.log`、
`fa3-8192-s{1,2,3}.ncu-rep`、逐指标 CSV、driver JSON，以及带命令、哈希和输入配置的 `fa3-summary.json`。
原始编译成功完成链接；`build_ext --inplace` 最后复制到不存在的 package 目录失败，
因此运行时通过显式 PYTHONPATH 加载 `build/lib.linux-x86_64-cpython-312/flash_attn_3/_C.abi3.so`。
未修改源代码来绕过此问题，实际加载的扩展路径和 SHA256 均在 driver JSON 中。
