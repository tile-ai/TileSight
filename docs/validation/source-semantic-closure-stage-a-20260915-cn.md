# 第一组：shuffle-up 与 tile atomic

状态：独立修改后复审 CODE PASS（`semantic_closure_design_review`）；不是四例全部端到端完成。

## 改动边界

基线 `2a42be5`，分支 `fix/source-semantic-closure-20260915`。上游版本见[实施计划](../plans/source-semantic-closure-20260915-cn.md)。

- 在现有 `ShuffleCallRule` 表登记 `tl.shfl_up_sync`，复用签名验证、线程域与工作量解释。
- `tl.tileop.atomicadd` 使用真实 builder 的 `src/src_value`、`dst` 及区域。Python 接口目标在前，builder 源在前，不照搬位置参数。
- 源区域 read、目标区域 atomic read-modify-write。目标 tile 决定一次操作的量，外层循环沿用 ownership 合同，不再乘 CTA 线程数。
- 注册表、目录、component 与覆盖规则同步登记实际调用。固定 TileLang `2d63708` 的 `src/op/atomic_add.cc:138` 有原始注册依据。
- 不改变成本模型、调度、驻留数、kernel、参数或 NCU/CUPTI 采集。

独立设计审阅通过。实现审阅发现同名 atomic 的 `use_tma` 和内存序边界；已改为仅支持普通 atomic、默认/relaxed 内存序。其余在创建访问事实之前保留 opaque 和明确诊断，不静默套用普通 atomic。新增真实 TIR 配置拒绝测试、producer→atomic→consumer 依赖测试。

## 验证

183 隔离目录 `/home/ang.gao/semantic-closure-20260915-525Nzu/workrepo`，Python `tilesight-tl012`，设置 `CUDA_VISIBLE_DEVICES=`、`TILELANG_DISABLE_CACHE=1`。本组不运行 GPU kernel。

```text
pytest tests/test_source_shuffle_calls.py tests/test_atomic_execution_counts.py tests/test_source_tile_atomic.py -q
58 passed

pytest tests/test_source_dependency_closure.py tests/test_ordered_async_access.py tests/test_source_synchronization.py tests/test_source_work_counts.py tests/test_source_residency_grid.py tests/test_source_pipeline_contracts.py tests/test_catalog_contracts.py -q
92 passed

# 本地以本 checkout PYTHONPATH 运行
pytest tests/test_catalog_inventory_b1.py -q
14 passed, 2 subtests passed
```

覆盖不同线程数、2×3 切片、标量/区域源、1/3 次循环、调度所有循环后的单次计量、编解码、依赖、配置拒绝及官方吞吐绑定。初次 B1 暴露新增 handler 缺 catalog owner；同步登记后重跑通过。配置测试曾引用错误诊断对象，改为 `bundle.semantic.diagnostics` 后通过。

正式 `tools.tileops_cases.batch --model-only` 八例结果保存在隔离目录同级 `stage-a-eight/`：

| 原失败测例 | 语义和 DAG | 当前结果 |
|---|---|---|
| cumsum-row-f16-8192x8192 | 完整，19 phases、28 dependencies | 完整 kernel-body latency 72.0896 µs |
| cumprod-row-f16-8192x8192 | 完整，19 phases、28 dependencies | 完整 kernel-body latency 72.0896 µs |
| attention-bwd-f16-s8192-h16-kv4 | 完整，31 phases、37 dependencies | II 已输出，完整时间仍受 shared 容量估计阻塞 |
| attention-bwd-f16-s8192-h16-kv16 | 完整，31 phases、37 dependencies | 同上 |

两例 backward 的已搜索顺序返回 II 4.064636–4.475431 µs。搜索未穷尽，不称全局最优/最差。完整时间仍报 `source launch exceeds configured H200 capacity`，归入 D 的资源估计调查，不放宽容量检查。

## 四例不退化对照

| 测例 | 修改前后 kernel-body latency | 对照 |
|---|---:|---|
| gemm-ws-f16-8192 | 2191.467054 µs | 相同 |
| gqa-ws-f16-s8192-h16-kv4-d128 | 817.974222 µs | 相同 |
| sum-simple-f16-8192x8192 | 36.049200 µs | 相同 |
| gelu-regcopy-bf16-67108864 | 71.231390 µs | 相同 |

四例 semantic 统计和全部最终结果字段相等。Sum/GELU 的周期和完整时间记录全部相等；GEMM/GQA 差异仅为语义摘要及派生 digest、operation_signature、schedule_id，数值、事件、资源记录相等，没有更改依赖边。

基线 archive 副本的 `baseline-four/` 四份正式 profile 均 complete；工具随后记录 git 身份时因 archive 不带 `.git` 报错。本组仅用已完成模型 profile 对照，不称基线工具级 gate 通过。修改后的八例在带 `.git` 副本运行，无此环境错误。

全套测试、wheel 验证和其余阶段尚未完成，两条独立全仓采集继续使用其冻结版本。
