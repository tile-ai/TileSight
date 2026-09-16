# 源层依赖与控制修复：主会话复核

日期：2026-09-16。基线：`92c5724`，审查对象为该基线之上的未提交修复。

## 结论

本轮范围内 **PASS，未发现阻塞提交的问题**。这不是全仓所有控制结构均已支持的结论，也不代表剩余测例均已得到 latency。此次复核没有修改产品实现，未 commit / push。

## 代码核对

- 同步操作参与集合与 actor 的线程范围分开保存；子集分支仅开放无状态 `mbarrier_arrive`，没有扩大为任意子集计算支持。
- 到达贡献、代数推进及分支汇合依赖采用实际参与者。公共反序列化检查同样拒绝不支持的部分参与操作和错误计数。
- `async_scope` 按内部 operation 的精确归属记录，不把父 region 的兄弟操作误标为异步；候选动作、同步分析与异步覆盖检查共用查询函数。
- `cp_async_barrier_noinc` 连接此前复制的完成事件与 barrier release；后续通知仍保留此前复制的完成约束，不因第一次通知而清空历史。
- persistent GQA 的原协议保留不支持及诊断，没有通过移动通知、修改代数或删除依赖来消除环。
- 修改未引入 kernel 名称分类，未修改 TileSight、成本模型、occupancy 或测例 kernel。

## 独立复测

逐文件 SHA-256 核对：6 个修改/新增的产品文件及 4 个修改/新增的测试文件，与 183 上受测副本完全一致。

在 `/home/ang.gao/scalar-identity-20260916-yZdEvM/repo` 使用：

```bash
CUDA_VISIBLE_DEVICES=-1 \
PYTHONDONTWRITEBYTECODE=1 \
PYTHONPATH=src:runtime/src \
TILESIGHT_SOURCE_ROOT=/home/ang.gao/tilesight-official-clean-48e4158-sw7etf/TileSight_author \
/home/ang.gao/miniforge3/envs/tilesight-tl012/bin/python -m pytest -q -rs \
  tests/test_source_synchronization.py \
  tests/test_source_async_scope.py \
  tests/test_source_async_copy.py \
  tests/test_source_finite_state.py \
  tests/test_source_pipeline_finite_candidate.py \
  tests/test_source_pipeline_finite_costs.py \
  tests/test_source_pipeline_quantity_context.py
```

结果：**70 passed，0 skipped，8.12 秒**。未使用 GPU 执行 kernel。

复核中首次未设置 `TILESIGHT_SOURCE_ROOT`，得到 56 passed / 14 skipped；随后一次误指向 checkout 的父目录，依赖加载失败。修正为上述真实 checkout 后全部通过；前两次不作为验收结果。

另行读取既有四代表完整回归证据，比较 `profile.json` 中非空的整个 `results` 和 `semantic_summary`，而不是仅比较最终 latency：

| 测例 | results | semantic_summary |
|---|---|---|
| GEMM | 与基线严格相等 | 与基线严格相等 |
| GQA | 与基线严格相等 | 与基线严格相等 |
| Sum | 与基线严格相等 | 与基线严格相等 |
| GELU | 与基线严格相等 | 与基线严格相等 |

证据目录：仓库外 `scalar-identity-results-20260916/final-results/` 与 `dependency-control-results-20260916/dependency-control-final-regression/`。本次没有重复运行这四项完整预测；最后 async-scope 收窄后的差异验证范围见原验证记录。

`git diff --check` 通过。

## 剩余边界

Shared Expert down 的跨 CTA 访问范围，MLA/DSA 的联合地址集合、线程私有状态和末尾共享数据顺序，以及 persistent GQA 的初始化协议疑点，仍按原报告保留。新增完整结果只有 gate-up，累计 **239/272**，不是本次重新全仓扫描结果。

详情见 [原验证记录](source-dependency-control-closure-20260916-cn.md)。
