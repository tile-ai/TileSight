# GEMM、GQA、Sum 新 NCU 联合验证

本记录对应四步计划的第 2 步，不是新一轮全仓 CUPTI 测试。实现、安装包及三例现场结果已通过独立代码与证据复核。不能把联合入口 `complete` 理解为每类观测都已采用。

## 测例和条件

使用仓库 `examples/kernels/` 的三个自包含示例，均从 Python/高层 TIR 进入纯模型；只在独立 runtime driver 中编译和执行。模型继续使用官方 TileSight `48e4158459bee5df830ae4ab7dda541edaa3dc4d` 的 H200 microbench 能力，不因 NCU 频率、利用率或 duration 改价。

| 测例 | 输入及配置 | GPU symbol |
|---|---|---|
| 显式 WS GEMM | M=N=K=8192，FP16，tile 128×128×64，3 stages，256 threads | `_gemm_main_kernel` |
| GQADenseWsKernel | B=1，Q=KV=8192，H=16，KV H=4，D=64，FP16，非 causal，scale=0.125，softcap=0，384 threads | `main_kernel` |
| Sum | M=N=8192，FP16，block_m=2，128 threads | `main_kernel` |

GEMM 显式传 `tl.disable_warp_specialized=true` 和 `[-O3,-DENABLE_BF16]`，保留源码自己写的 WS；GQA 显式传 fast-math、disable-thread-storage-sync 及其示例完整 compile_flags；Sum 使用空选项。完整有序选项在归档 `run-04/config.json`、各例 `compile-options.json` 及 receipt 中，不从名称推断。

- 183 H200，GPU UUID `GPU-a4b256c9-c56a-0ef5-19fa-482196cc3274`，132 SM，驱动 595.71.05；TileLang 0.1.12；NCU 2026.1.1。
- `nvidia-smi` 采集前 SM/memory 为 1500/3201 MHz；NCU 三例 SM 平均频率分别约 1.4930/1.4947/1.4746 GHz，原始观测保留。没有把这些数值写入官方成本表。
- 每次 driver 5 次 warmup；`profile_from_start=off`，目标调用 1 次；application replay，cache/clock control 均为 none。输入零初始化，未做数值正确性验证。NCU 多遍应用重放不是一组 CUPTI 重复统计样本。
- `TILELANG_DISABLE_CACHE=1`；新输出目录、新 venv 和双 wheel。本地中转，无远端 git 下载。NCU 子进程每遍重新解析和编译，因此 GQA 采集比一次 kernel 调用慢很多。
- 三例 capture 均为 partial，唯一缺项是设备/NCU 没有发布的 `sfu_utilization_pct`；所列时长、资源、访存指标均取得，原始 `.ncu-rep`、CSV、stdout、请求和 receipt 完整保留。

## 数值与采用范围

单位均为微秒；相对差异 `(模型-NCU)/NCU`。纯模型与第 1 步完全相等。

| 测例 | 纯模型 | 联合 | NCU | 纯模型差异 | 联合差异 | 执行条件 | 访存计数 |
|---|---:|---:|---:|---:|---:|---|---|
| GEMM | 2671.755831319 | 3121.908706118 | 2405.184 | +11.08% | +29.80% | 采用 | 采用 |
| GQA | 502.698636550 | 502.698636550 | 729.504 | −31.09% | −31.09% | 采用 | 未采用 |
| Sum | 36.621409524 | 37.814647619 | 37.024 | −1.09% | +2.14% | 采用 | 采用 |

没有给出独立定标环境的完整参考元数据，因此报告的 environment 为 unknown、accuracy_assessment 为 not_assessed；这些数值差异可比较，但不包装为精度验收或新定标。

### 真正采用的内容

- 三例均核对同源 manifest、实际输入 shape/dtype、编译选项、grid/block、单 kernel 和设备身份。NCU 理论资源容量进入联合模型，保留源估计，不以 achieved occupancy 推出容量。
- GEMM、GQA 的资源理论上限均为 1 CTA/SM。Sum 的寄存器、shared-memory 理论上限均为 6 CTA/SM；native provenance 的 configured/effective 值也都是 6，没有缩至 4。其每 wave 792 CTA（132×6），5 个完整 wave，加尾部 136 CTA，共 6 waves。资源上限与实际消费值分别核验，不按字段名字推断。
- GEMM、Sum 的四个集合 `ddr/read/all`、`ddr/write/all`、`l2/read/all`、`l2/write/all` 真正进入官方访存需求。每组守恒，回灌后每次需求乘完整执行次数还原分配总量，且 native 消费的 memory digest 与解释对象相同。
- 存在直接 L2/read 总量时不再叠加 LSU global-read 命中计数派生流量；该派生候选明确 not_applied，避免双重计费。非零命中反馈的数学由合同测试覆盖，本批没有为验证同一功能重复采集第二套指标。

### GQA 未采用的内容

四组流量在 association 中通过候选筛选，但 native 使用的 demand binder 返回 `cache_request_count_excludes_external_occurrences`，owner 为 `persistent_assignment`，因此 `applied_memory=false`，原始数字只保留在报告。

这不表示该 GQA kernel 是 persistent。现有 `build_source_multiplicity_ledger` 把传入的 `externally_iterated_axis_ids` 也登记为 `persistent_assignment`；本例对应有限异步流水实例拥有的时间轴。当前回灌接口还不能把该实例集合完整发生次数传给访存绑定器。第 3 步需随通用时间轴/实例计数处理复查，不能删掉拒绝条件就宣称已采用。

NCU 时长、频率、TC/CUDA 等利用率、实际 occupancy、stall、bank conflict、local/spill、atomic、动态指令和分支计数只用于独立诊断。没有把它们当作 Phase 实测时长。请求数、TMA 指标和不能等价映射的命中统计也只报告；具体原因逐项保留在 `selection`。

## 本轮发现并修复的问题

1. `get_tir` 名称不一定等于 GPU symbol；测试配置显式提供 symbol，不猜编译器后缀。
2. TVM 原始结构 hash 在跨进程中变化，导致同一 GEMM 匹配失败。新 runtime manifest v2 用源文件、参数、规范化 IR 等稳定身份；原 hash 和 source index 保留为进程内证据。旧 v1 规则不放宽。见[身份设计](../design/runtime-source-identity-v2-20260914-cn.md)。
3. GQA 动态 shape 和原 JIT 编译选项未被测试 driver 完整传递。使用现有维度求值器和显式选项合同，编译前验证，request/receipt 检查实际输入及选项。
4. GEMM 的缓存 `request_count=4096` 漏掉 128 次循环，曾得到错误联合值 228.043 ms。现在 load A/B 各 524288 次、循环外 store 4096 次；完整次数同时用于权重和归一。见[发生次数设计](../design/runtime-occurrence-binding-20260914-cn.md)。

失败目录 run-01（symbol）、run-02（身份）、run-03（错误次数及旧 driver 配置）保留，不用最终结果覆盖。run-03 的采集未声明本轮完整编译选项，不混作最终配置。

## 测试和发布产物

- 本地定向回归：127 passed、10 skipped；随后新增的真实分支 3 个测试已在 183 测试集中通过。
- 183 安装包定向回归：137 passed、3 skipped；三个官方绑定测试指定源码路径后单独 3 passed。去重后共 140 个测试通过，不把补跑重复累加。
- 旧 v1 GELU 原观测重放：纯模型 71.231390476 µs、联合 71.246403348 µs，保持不变；没有重新采 GELU。
- 根 wheel SHA256：`0664c43fe15adbf4253272550d59766818c87a9cdc3e627a746fe696cb08d1cc`。
- runtime wheel SHA256：`e81ccfe34a8cd7537b8fc557320bc14047200c1d00490477ab9fb89f91d26dca`。

这不是全仓完整测试；既有旧 fixture 问题没有靠重新录制预期值隐藏。

## 保留问题

- 采用真实流量不保证最终时长更接近测量。GEMM 中源估计 L2 read 为 9.760 GB，观测为 17.509 GB，联合输入发生明显变化；官方成本与调度未拟合 NCU。
- Sum 的逻辑输出仅 16 KiB，NCU DRAM write 却为 4,372,480 B。不能把所有层级流量直接称作源代码显式 store；写回和测量缓存条件的影响应另外解释。本轮仍按已审阅的需求比例分配假设记录，没有新增成本公式。
- 周期计数已修正，但旧 baseline-flow 诊断仍按原缓存请求数比较，可能返回 insufficient_evidence；不影响实际采用，不冒充已完成诊断口径统一。
- GQA 有限流水实例的完整发生次数回灌尚未支持；spill 归属和阶段实测起止仍在范围之外。

## 证据位置

183：`/home/ang.gao/runtime-representatives-20260914-zRHElgbl/`；最终 `run-04/`，安装/工具/测试 `v3/`，老 GELU 复算 `v3/legacy-gelu-joint.json`。本地同名任务目录与仓库并列。

`run04-evidence.tgz` 保存最终三例原始捕获、输入、独立和联合 HTML/CSV/JSON、完整采用表、工具副本及测试；SHA256 `f2f5cc5151ab3b7032a743a226c0ba981a6daa20876ccc43445b93603e4b2a33`。不把大型原始实验产物加入 Git。

## 独立审阅结论

`runtime_cross_process_identity_review` 完成身份与 driver 的设计/代码审阅；`runtime_periodic_occurrence_design_review` 完成次数设计审阅，指出并关闭 predicate 检查遗漏，补真实分支 CPU 测试。

`runtime_main_integration_review` 最终 PASS：独立只读核验三例原始文件摘要、请求/receipt 身份和配置、索引、实际 native memory 摘要、采用组双向守恒、安装包和测试 XML。确认 GQA 未采用访存、Sum effective residency=6、原模型及旧 GELU 不变，未重复 GPU 采集。后续进入第 3 步，复查有限实例计数接口；不把这项待办写成已支持。
