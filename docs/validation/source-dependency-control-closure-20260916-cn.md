# 源层依赖与控制补齐：验证记录

基线 `92c5724`，方案见 [设计文档](../design/source-dependency-control-closure-20260916-cn.md)。
本轮不修改成本模型、TileSight、occupancy 或测试 kernel；不进行 GPU 编译、NCU / CUPTI 采集，也不按 kernel 名称选择规则。所有源层检查设置 `CUDA_VISIBLE_DEVICES=-1`。

## 结果概览

| 测例 | 本轮完成 | 尚未完成 |
|---|---|---|
| shared-expert-dense-gate-up | 子集 barrier 通知、完整有限同步、正式模型输出 `5.064364951041017e-6 s` | 未比较实测精度 |
| shared-expert-dense-down | 子集 barrier 通知、完整有限同步 | 跨 CTA 访问范围：`cta_memory_unknown_or_out_of_bounds_buffer_extent:access:0067` |
| attention-mla-decode-split1-k8192 | async_scope 精确操作归属；noinc 到达与之前 copy completion 的 AND join；完整有限同步 | 访问矩形表达和部分共享数据版本顺序未闭合；不宣称有完整 latency |
| attention-dsa-ws-decode-q1-k8192 | 同上，完整有限同步 | 访问矩形表达、线程私有状态读写及末尾共享数据顺序未闭合 |
| unmapped-gqa-ws-persistent-noncausal-8192 | 源协议定位、最小正反验证 | 保留 unsupported；不得移位 generation 或修改 kernel 来制造通过 |

按前轮 **238/272** 的累计结果，仅 gate-up 新增完整 latency，因此累计为 **239/272，剩余 33 项**。这不是重新扫描全仓的结果，不能将同步证明 complete 等同于模型 latency complete。GatedDeltaNet 仍按用户要求暂缓。

## A：参与范围

Shared Expert 的 actor 仍是 128 线程组。`tx % 32 == 0` 内的 `mbarrier_arrive` 每组贡献 4 个线程，两组共 8，与 empty barrier 的源码人数匹配；producer 的 full barrier 仍贡献 128。

实现给同步 action 保留实际参与坐标，按参与者建立顺序前沿，按 `(barrier, slot, thread)` 推进到达轮次。互斥子集向同一 barrier 通知可归入同一代，不因有两条 call 就错分两代。普通子集 workload、私有状态更新、异步集体操作仍不在本次支持范围。

公共反序列化与验证器同样限制该范围。named barrier 按 warp 到达，不能套用 scalar mbarrier 的 lane 计数；本轮 proper subset 只开放 `mbarrier_arrive`。

独立审阅：DESIGN PASS；首次代码审阅补充公共合同拒绝反例；随后补 named-barrier 协议边界，最终 CODE PASS。

## B：异步复制与共享数据

`async_scope=1` 原有 annotation 指向父 region，不能直接把兄弟操作也判成异步。新增精确的 scope→operation 证据，candidate completion、同步解释及异步覆盖检查共用一套识别。仅支持直接、同 dtype 的 global BufferLoad→shared BufferStore；不支持的 scope 操作明确拒绝。

`cp_async_barrier_noinc` 不是“到达计数不变”。它在此前本线程 cp.async 完成后到达，人数已经包含在 barrier 初始人数内。通知 A 之后再发出复制 B、通知 B，后者仍关联此前 A+B 的完成；不会在第一次通知时清空历史。协议依据见设计文档的官方 PTX 链接。

两个真实 case 的有限同步均从 incomplete 变为 complete，但完整访问证明仍 incomplete：

| 项目 | MLA | DSA |
|---|---:|---:|
| 相关多维地址暂不能表示为现有独立矩形 | 9216 | 144 |
| 读版本未确定 | 641 | 25 |
| 未排序的访问对 | 1 | 673 |
| 写前沿尚不能证明 | 1 | 0 |

以上是展开后的诊断实例数，不是独立 bug 数，也不是 kernel 数。部分读版本缺失由复制地址未能形成矩形导致，不能重复解读成多个不同根因。

主要剩余问题：

- `tx // 8` 与 `tx % 8` 同时参与行列地址，现有访问几何检查按“共享同一变化轴”保守拒绝；需要独立设计精确联合地址像，而不是删去相关性检查。
- DSA 的 `indices_local` / `is_kv_valid` 等线程私有地址状态仍有访问顺序疑问，不能将不同线程的状态当作一个共享值。
- 两例的 `sum_exp_shared` 都在最后的 ready 通知之后由一组写入、另一组读出，当前源层事件中未证明对应的后续同步。需要核对源码协议，不能擅加依赖。
- 静态 source DAG 的 alias 依赖疑问仍保持可见；没有因有限同步成功就取消 formal entry 的完整性要求。

独立审阅：DESIGN PASS、CODE PASS。未承诺上述两个 kernel 已被完整后端消费。

## C：persistent GQA 的初始通知

两个 consumer 的实际源码顺序为：

```text
consumer 1: arrive(1,256) → sync(1,256) → QK → arrive(2,256)
consumer 2:                 sync(2,256) → QK → arrive(1,256)
```

独立审查确认 producer 没有为 named barrier 1/2 提供另一份初始通知。在这一交替协议下，同组的预通知不能当作另一组线程的到达；同 warp 在 barrier reset 前再次执行同 barrier 指令也受到 PTX 协议约束。

最小测试保留两轮交替通知：原来的同组初始化产生事件环与残缺 generation；对照中由对端提供初始通知则 complete。这是定位用的合成对照，**没有修改真实 kernel，也不是硬件死锁实测**。本步不更改生产 generation 配对来“做绿”。独立诊断审阅 PASS。

## 测试与回归

183 固定环境：`/home/ang.gao/miniforge3/envs/tilesight-tl012/bin/python`。
TileLang v0.1.12 checkout：`2d63708c8ad57196051c4636a1167c5453c73a48`。
TileSight：`48e4158459bee5df830ae4ab7dda541edaa3dc4d`，官方 H200 microbench 配置。
TileOps vendored 来源：`ec7637d9bc886aceb861a4c99782ac9b42c614cf`。

最终针对性测试 **70 passed，0 skipped**：

- `test_source_synchronization.py`
- `test_source_async_scope.py`
- `test_source_async_copy.py`
- `test_source_finite_state.py`
- `test_source_pipeline_finite_candidate.py`
- `test_source_pipeline_finite_costs.py`
- `test_source_pipeline_quantity_context.py`

步骤 A 的四代表正式入口回归，完整 `results` 和 `semantic_summary` 均与上一轮精确相等：

| 测例 | kernel-body latency（µs） |
|---|---:|
| gemm-ws-f16-8192 | 2191.467054343877 |
| gqa-ws-f16-s8192-h16-kv4-d128 | 817.9742219275053 |
| sum-simple-f16-8192x8192 | 36.0492 |
| gelu-regcopy-bf16-67108864 | 71.23139047619047 |

最终 B/C 完成后的同四例也在独立新目录完成正式回归：完整 `results` 与 `semantic_summary` 均与基线精确相等。

收尾的独立审阅核实上游不支持嵌套 async scope，也没有“value=0 关闭”的协议。随后只增加嵌套 / 非 1 值明确拒绝及两个反例，70 项测试全部通过。为避免重复昂贵完整预测，对这最后的边界补充另做源层差异验证：四代表重新取得 PrimFunc、构建语义树，`async_scope` 和精确 scope 注记数量均为 **0**；最后的拒绝分支不会影响它们。独立审阅认可复用上述完整回归，而不是将其声称为最后补充后再次执行的完整预测。

方案、实现、C 诊断和最终报告均已独立审阅通过。

## 原始证据

183 基目录 `/home/ang.gao/scalar-identity-20260916-yZdEvM/`，未覆盖旧结果：

- `dependency-stage-a/`：两例完整 TIR 与同步记录。
- `dependency-stage-a-model/`：两例正式入口结果、输入、身份与日志。
- `dependency-stage-a-regression/`：四代表步骤 A 回归。
- `dependency-stage-b/`、`dependency-stage-b-data/`：两例精确同步与访问证明。
- `dependency-control-final-tests.xml`：70 项最终合同测试。
- `dependency-control-final-regression/`：最终四代表完整回归。

本地副本在仓库外 `../dependency-control-results-20260916/`，包括 A 的 TIR / 同步 / 正式模型结果、B 的 TIR / 同步 / 访问证明、最终 XML 与最终四代表回归。A 阶段四代表中间回归仅远程保留，不重复拷贝。所有模型调用复用固定测例表，不调用 Op.forward；原始 case 配置保存在各批次 request / inventory / case-result 中。
