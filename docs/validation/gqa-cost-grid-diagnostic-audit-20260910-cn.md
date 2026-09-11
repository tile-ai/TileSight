# GQA 官方成本与 CTA/grid 组合独立审计

日期：2026-09-10。审计对象为 adapter `819369d`、官方 TileSight `48e4158459bee5df830ae4ab7dda541edaa3dc4d`，固定输入为 `artifacts/gqa-dense-ws-20260910/stage4-reviewed-final/result-{8192,16384,softcap}/profile.json` 及同目录源 TIR。仅源层、官方代码和 CPU 核算；未读取 CUDA 编译产物，未用 CUPTI 反推参数，未修改生产代码。

## 结论与问题等级

1. **明确语义成本缺失：不同 dtype 的 typed copy 被全部视为零计算 transfer。** FP32 fragment→FP16 fragment 的转换因此得到零 Timing；并未错误地计入 SMEM。输出 fragment→shared 的转换也遗漏，但 shared 写流量保留。
2. **未发现秒/微秒或 device→SM 的重复缩放错误。** 计算与访存均使用整卡能力乘 `132/0.9` 得到每 SM 的资源服务时间，actor 共用资源名，grid 再按驻留数聚合。
3. **正式三例结果均被非构造性 grid 资源界主导。** 有限 CTA 内已有依赖/资源约束；摘要再丢失其资源使用时序，以 `max(T_CTA, residency × max(S_resource))` 给出驻留组必要界。模型正确披露了该范围，但该值不保证存在可实现的并发 CTA 排程。
4. **每个 phase 的资源服务量被当作完成延迟，且不同资源完全重叠。** 这遵循官方 `OpGroup`，却没有表达每 actor 吞吐上限、指令/数据相关延迟、共同发射能力或 reduction 通信。属于当前成本能力的范围，不能由总 CUPTI 时间定位为一个确定常数。

## 1. 单位、数量与资源归属

`operation_costs.py:343-350` 将 pointwise 的标量次数传给官方 `ScalarWorkSpec`，`semantic_flops_per_op=issue_equivalent_flops_per_op=1`。官方 `ops/throughput.py:256-274` 用 `issue_equivalent_flops / capacity_per_s` 得到秒；tensor GEMM 的两个 FLOP/MAC 来自官方 `ops/schema.py:416`。adapter `operation_costs.py:443-468` 乘 `arch.sm_count / make_op_group.max_util`，这里是 `132/0.9`。这与官方 `overlap_analysis.py:225-238` 的访存和计算公式一致。microbench architecture 的 `compute_max_util=1` 不替换该函数默认 `max_util=0.9`；这个额外折减使预测变慢约 11.1%，方向不能解释低估。

8192 固定 profile 对有限实例求和得到 tensor 工作 `268435456` FLOP/CTA；这是 `64` 个 KV tile × 两次 GEMM × `2×128×128×64` FLOP，没有把两个 consumer 各自 64 行重复扩成 128 行。其服务时间为 `268435456 / 927754e9 × 132 / 0.9 = 42.436393 µs`。16384 恰好两倍。`source_pipeline_costs.py:285-319` 先把有限实例迭代轴作为 externally iterated axes 传给同一 `source_work`，随后按实例复用 phase Timing；grid 轴不在这一步乘入。

计算服务按 `tensor/cuda/sfu` 汇总（`operation_costs.py:536-552`），访存按 `ddr/l2/l1_5/smem`（`memory_costs.py:506-556`）。`source_pipeline.py:48` 原样保留资源名称，没有 actor 后缀；两个 consumer 不会各领取一份独立 SM tensor/SFU 峰值。另一方面，计算服务直接允许单个 actor 使用整个 SM 的 nominal capacity，并未以 actor 的 warp 数、partition 归属或指令发射可用度施加更细约束。这是“共享服务不重复”与“actor 峰值适用性未证明”两个不同问题。

官方 CUDA throughput resolver 主要按 engine/dtype 选表（`ops/throughput.py:178-190`），并不按 `add/mul/max/div/cast` 各自建立能力。当前 pointwise 单标量 issue weight=1 与由 FMA 定义的 FLOP/s 表之间的适配，应保留为能力契约审计项。不能因 FMA 是 2 FLOP 就自动把所有 CUDA 服务乘二，也不能把 `fallback=none` 解读成该 opcode 已独立 microbenchmark 验证。

## 2. 三组冻结核算

下表单位均为 µs，资源列为一个完整 CTA 各资源服务时间之和；不是实测 phase 时间。

| 场景 | 有限 CTA | CUDA | DDR | L1.5 | L2 | SFU | SMEM | Tensor |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 8192 | 61.220502 | 17.193951 | 1.791163 | 24.485677 | 4.402439 | 37.860003 | 39.778268 | 42.436393 |
| 16384 | 121.318809 | 34.365081 | 0.858210 | 48.594651 | 5.366437 | 75.724593 | 79.291936 | 84.872786 |
| 8192 softcap | 103.539296 | 37.711723 | 1.791163 | 24.485677 | 4.402439 | 75.431069 | 39.778268 | 42.436393 |

逐实例 latency 直接求和分别是 `113.241856 / 225.423753 / 165.113142 µs`，体现有限 CTA 排程内部已经存在重叠。这只是“所有 phase 顺序服务”的核算参照，不能替换源依赖或当作真实时长。

`source_pipeline_grid.py:96-100` 汇总全部有限实例资源服务；`:119-137` 构造 `Timing(T_CTA, total_resource_services)`，所有摘要 resource offset 为零；`:153-163` 固定 `multi_cta_policy="resource_bound"`。官方 `native_executor.py:1867-1896` 实现：

`T_group(r) = max(T_CTA, r × max_resource(S_resource))`。

当前共享声明 `98376 B/CTA`，官方 shared capacity `233472 B/SM`，驻留估计 `r=2`。8192 有 `1024 CTA`，每 wave 容量 `132×2=264`，3 full waves 加232 CTA tail。tail 仍有部分 SM 承担两 CTA，因此官方 `:2258-2262` 的 tail residency 是2；不是把 tail duration 简单乘 `232/264`。16384 为7 full waves加200 CTA tail，仍按8组计算。

| 场景 | `T_group(2)` | wave 数 | 正式模型 | 条件诊断 r=1 | CUPTI（仅参照） |
|---|---:|---:|---:|---:|---:|
| 8192 | 84.872786 | 4 | 339.491146 | 489.764019 | 731.611 |
| 16384 | 169.745573 | 8 | 1357.964583 | 1941.100949 | 2868.380 |
| softcap | 150.862139 | 4 | 603.448555 | 828.314365 | 1031.273 |

因此 8192 的 CTA latency 从61.220502增加到84.872786 µs以前，保持资源总量不变的修正完全不会改变正式 grid 值；16384/softcap 的相应阈值为169.745573/150.862139 µs。正式 best/worst 三例均相等，也不证明时序已唯一确定：冻结 profile 的 `search_complete=false`，而资源总量界会抹平不同 finite witness 的差别。

这是两层不同的理想化，不是把同一资源又除一次 residency。改进时应把原有限 DAG/依赖/token/资源映射交给官方 resident product-DAG 调度（`tilesight_new_api/resident_schedule.py:54-57,95-114`），保留 SM-shared 与 CTA-local 的区别；仅把当前摘要的 `multi_cta_policy` 字符串改成 constructive 不能恢复已经丢弃的时序。资源界适合保留为可核算下界或显式模型范围。

## 3. latency 的意义与组合边界

官方 `HardwareUsage.total_full_overlap` 与 `OpGroup.latency`（`overlap_analysis.py:54-59,92-95`）只取各资源服务时间最大值。adapter 的 operation（`:549`）、memory（`:553`）、combined（`periodic.py:311-326`）都采用这个约定。`_combine_phase_timing` 不保留输入 Timing.latency，而从 resources 重建；当前输入本来都是相同的 max，因此这尚不是三例的额外延迟丢失 bug，但今后加入独立 latency 时此处会成为必须修正的契约边界。

官方 `Timing` 本身可表达 latency 大于 resource reservation，且验证 reservation 必须在完成前结束（`tilesight_new_api/ir.py:139-163`）。因此可扩展的接口已经存在。源上证明的串行阶段应保留为子阶段/依赖；吞吐服务与完成延迟应分开；未知的 actor issue、shared bank conflict、reduction shuffle 等不宜凭 CUPTI 总差额加进某个 phase。memory evidence 目前也明确为 `timing_scope="bandwidth_only"`（`memory_costs.py:577`）。

## 4. typed copy 漏转换：明确的通用修复候选

源 TIR `kernel.tir.txt:41-42,103,131,161,175,203,231,261,275` 显示 score FP32 fragment→FP16 fragment，以及 output FP32 fragment→FP16 shared。`lowering/work.py:1558-1604` 的 `_transfer` 完整保留两侧访问 footprint，却无条件生成 `kind="transfer", flops=0`；`operation_costs.py:249-250` 随后无条件返回无 compute。

冻结记录可直接定位：`operation:0020/0033/0064/0077` 各次 read 为 FP32 fragment `32768 B`，write 为 FP16 fragment `16384 B`，即8192个元素。它们的 operation binding 为 not_applicable，memory binding 同样 not_applicable，combined Timing 为零。`operation:0052/0096` 的 FP32 fragment→FP16 shared 每次只留下 `8192 B` shared write，转换也遗漏。

`memory_costs.py:190-210` 只计 shared/dynamic_shared；`:431-440` 将 fragment 标记 local_no_service。所以本例不存在 fragment→fragment 被计 SMEM 的错误。

通用设计建议：保持同一个语义操作的 compute/access 分面，access 继续使用已证明的读写域和各自 dtype/字节数；不同 dtype 时 compute 附加显式 conversion 工作，次数按目标逻辑元素数，并验证源/目的元素映射。禁止按最大字节数除目标字宽推算：这里32768/2会错误得到16384次转换。不得再乘128个 actor 线程，也不得重新乘外部已枚举的KV迭代轴。同 dtype fragment copy 可保持无语义算术/无外部内存服务，但这个零不证明实际寄存器搬运指令已消除。

官方没有专用 FP32→FP16 cast throughput 表。本轮 CPU 调用官方 `make_elementwise(input_storage_dtype=fp32, result_storage_dtype=fp16, compute_dtype=fp32, op_class=cast, semantic_flops=0, issue_weight=1)` 成功返回 `capacity=49.47e12 flop_equivalent/s, source=arch.fp32_cuda_core_flops, fallback=none`。8192次转换对应整卡服务 `1.6559531e-10 s`，按当前 `132/0.9` 折为 `0.024287312 µs`。resolver 实际忽略 source/destination dtype pair 和 opcode，只看 engine/compute dtype；因此该结果是通用CUDA吞吐 proxy，不能标成独立cast microbenchmark。若使用该现有能力，须明确 issue dtype、source/destination pair、单位及低置信来源；也可先报告 unsupported conversion capacity。修复语义漏项与宣称成本精确是两个独立验收点。

## 5. 寄存器、时钟与其他输入范围

源 TIR `:64,80,179` 有 producer128线程 `set_max_nreg(24,0)`、两组consumer各128线程 `set_max_nreg(240,1)`。adapter 的 decoder 将其列为 register_allocation_hint（`tilelang_decoder.py:53`），semantic extractor `:2681-2706` 利用模式构造 actor intent。`source_pipeline_grid.py:37-49` 的 residency 仅使用 threads/warps/blocks/shared。

条件核算：若三个线程组必须同时实际持有对应寄存器配额，则 `256×240 + 128×24 = 64512` 个32位寄存器，即 `258048 B/CTA`，官方 `h200_sxm.py:24` 的 `256 KiB/SM` 只容一 CTA。但 requested cap 不能未经证明等同实际 reserve；源证据也不能直接提供运行时准入/分区/持有状态。因此这里是保留 source policy 的条件 scenario，不应把它默默升级成测得 occupancy 或直接替代正式 r=2。

官方 `h200_sxm.py:77-105` 的 microbench 频率是1.73GHz，实测1.50GHz。固定表并不会随单独改 freq 自动重算；甚至 int32 CUDA 仍保留构造器1.83GHz推导值 `30.91968e12`（本次 CPU 核对），softcap 的 bool alias→int32 因而也使用该值。这是架构表溯源/一致性缺口，非 adapter 秒单位错误。应采用带测量条件的官方能力快照或明确频率域，不能把整条 kernel 时间统一乘频率比当成新预测。

验证为只读 CPU 核算：逐有限实例汇总、闭式复核官方 grid 方程、官方 generic elementwise cast 能力调用。报告外未新增或修改任何任务文件；未实施任何候选方案。
