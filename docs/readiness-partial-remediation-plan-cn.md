# TileOps readiness-partial 系统修复方案

> 状态：W0/W1 已实施；W2/W3 待实施  
> TileOps revision：`95ba6cae78856ec2f610535fde3d44df198d39e8`  
> W0/W1 证据：[tileops-work-facet-w0-w1-gate-summary.json](manifests/tileops-work-facet-w0-w1-gate-summary.json)

## 1. 目标

修复全仓扫描中 138 个 readiness-partial kernel class，但不按 kernel family 增加
hotfix，也不通过 fallback 把数字直接改成零。readiness 只表示 semantic、Work、
topology 与 TileSight assembly 事实闭合；它不承诺 calibration 覆盖或 CUPTI 精度。

本阶段不处理不可实例化入口、多 kernel op、CUPTI 误差或缓存模型。

## 2. 基线缺口

138 个 class 的主要根因是：

| 根因 | class 数 |
|---|---:|
| pointwise address projection unproved | 93 |
| expression semantics unsupported | 47 |
| pointwise symbolic domain | 8 |
| transfer symbolic footprint | 4 |
| pointwise footprint symbolic | 1 |

这些集合有重叠。`DAG_PHASE_WORK_INCOMPLETE` 只是派生结果，禁止针对它增加规则。

## 3. 总体原则

```text
semantic facts
→ independent compute/access/synchronization facets
→ phase projection with guarded alternatives
→ component service closure
→ calibration-key binding
→ TileSight assembly
→ numeric result only when every boundary is complete
```

关键不变量：

1. extractor、component selection 与 cost key 使用同一套 facet facts；
2. 未被 component 消费的 global/shared service 必须阻止 latency；
3. incomplete facet 保留 value 中可证明的部分和直接 evidence；
4. scanner/gate 读取结构化报告，不解析日志文本；
5. 全仓扫描只暴露问题，不在扫描循环中写 family hotfix。

## 4. W0：事实审计

W0 冻结 191-class observation，并审计每个 operation 的 buffer scope、access kind、
explicit transfer 与 direct non-transfer access。其结论证明：local fragment 地址
投影失败可以与 compute 解耦，但 direct global/SMEM service 不能被忽略。

Gate：只增加审计工具，不改变生产结果。

## 5. W1：Work facet 与 service closure

W1 已完成：

- `InterpretedWork` 拆分 compute/access/synchronization；
- `PhaseWorkProjection` 携带完整 guarded facet alternatives；
- component 声明 required facets、consumed scopes 和 facet-derived key；
- transfer/access 单一事实绑定；
- typed synchronization；
- atomic fail-closed；
- scanner 输出直接 facet evidence；
- access-service closure 覆盖所有 Work kind，而非只检查 pointwise global bool。

Gate：本地完整回归、H200 Stage 6 official-call 回归、191-class numeric scan，以及
机器可读 W0/W1 对比 summary 全部通过。

## 6. W2：CallSurface 与 Work taxonomy 统一

目标：让 semantic call identity、expression opcode 和 cost category 由同一个
versioned registry 管理。

工作项：

- 为已审计的 SFU、conversion、compare、address、cross-lane surface 注册 canonical
  semantics；
- `_expression_histogram()` 只消费 canonical facts，不二次按字符串猜类别；
- `access_ptr`、shuffle/allreduce、atomic、cumsum 保留独立 component 边界；
- semantic complete 但无 calibration 的 opcode 应进入 cost-incomplete，不得 fallback。

Gate：47 个 expression-affected class 的定向扫描；未知 surface 继续 fail-closed。

## 7. W3：统一 BindingEnvironment

合并 Work、topology 与 transfer 当前分散的符号解析：

```text
compile specialization
PrimFunc scalar constants
concrete buffer shapes
explicit runtime bindings
proved integer derived expressions
→ conflict-checked BindingEnvironment with provenance
```

Gate：处理 8 个 pointwise symbolic、4 个 transfer symbolic 和 1 个 footprint
symbolic class；同名冲突与缺失 provenance 必须拒绝。

## 8. W4：一次全量 H200 gate

W2/W3 开发期间运行定向反例；两者完成后只运行一次新的 191-class 全量 gate，避免
重复 fresh compile 膨胀。比较项包括：

- 固定 observed class 分母；
- entry/semantic hard failure 不增加；
- readiness 变化均有结构化原因；
- latency 只在 component、calibration 和 TileSight evidence 全闭合时产生；
- withdrawal 必须列出具体未建模 service，不能只标记为 regression。

## 9. 成功标准

成功不是把 138 改成 0，而是让每个结果都满足：

```text
真实 semantic fact
→ consumer-required fact 决定 readiness
→ 完整 Work/service closure 才进入 cost
→ calibration 覆盖才进入 TileSight numeric
```

任何 remaining partial 都必须带稳定 code、boundary、operation/phase ID 和 evidence。
