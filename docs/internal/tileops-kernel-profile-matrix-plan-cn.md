# TileOps kernel 级 profiling 矩阵方案

> 状态：实施中
>
> 分析单位：一个具体 kernel specialization；`Op` 只提供发现来源

## 1. 行身份

矩阵每行由以下四部分唯一确定：

```text
(kernel class, workload parameters, kernel config, target/device)
```

同一 `Op` 发现多个 kernel 时形成多行。不得把其中一个 kernel 的支持状态或延迟提升为
整个 Op 的结论，也不在本轮求多 kernel Op 的总延迟。

### 扫描期冻结规则

全仓扫描期间冻结生产分析链：不得修改 semantic decoder、structural topology、Work
interpreter、cost oracle、calibration matcher 或 TileSight assembly 来让某一行变绿。扫描期
只允许增加：

- 静态 inventory 与 concrete fixture；
- 原始 TIR/public report/CUPTI evidence；
- 机器可读 disposition 和问题台账；
- 不改变分析行为的扫描工具与报告渲染。

所有失败先形成问题并集，再按共同根因分族。只有扫描完成并通过独立设计审查后，才进入
系统修改；禁止 kernel/Op 名称分支、预期值改写和逐 case hotfix。

## 2. 表字段

| 字段 | 含义 |
|---|---|
| kernel | TileOps kernel class 与稳定 specialization/profile ID |
| owning/discovering Op | `Op.iter_kernels()` 的来源关系；只作 provenance |
| workload parameters | 输入 shape、dtype、transpose、causal、softcap 等问题参数 |
| kernel config | block/tile、threads、num_stages 及其他 `get_tir` 参数 |
| extern disposition | concrete TIR 是否出现 `call_extern`；出现即从本轮数值矩阵剔除 |
| bound type | `periodic steady II`、`full-native kernel duration` 或 `analysis-only/opaque` |
| theoretically supported | 事实完整、拓扑可闭合、Work 可解释、所需 calibration key 可构造 |
| actually supported | 真实 specialization 通过 public adapter + official TileSight gate |
| model estimate | 与 bound type 同 scope 的秒数；periodic 同时保留 best/selected/worst |
| H200 measurement | CUPTI kernel duration 的 mean/std/sample count，或 sweep slope/R² |
| relative error | `(model - measurement) / measurement`；仅比较同 scope |
| evidence | source/TIR/profile/calibration/CUPTI artifact digest 与诊断 |

## 3. extern 排除边界

源码 AST 中出现 `call_extern` 只标记为 `extern_candidate`。最终排除必须针对 concrete
specialization materialize TIR 后再做 census；原因是 Python 条件分支可能在 specialization
时消掉 extern。排除行仍保留在静态 inventory 中，并明确 `excluded_call_extern`，但不进入
“理论支持率”和误差统计的分母。

## 4. 支持性判定

“理论上支持”不是按 kernel/Op 名称分类，而是以下严格链条全部成立：

```text
single concrete PrimFunc
→ no call_extern / no opaque semantic work
→ semantic coverage complete
→ topology and dependency readiness complete
→ periodic or full-native request exists
→ every Work/calibration key is constructible
```

“实际支持”只由同一个 concrete kernel 调用 public API 的结果决定。理论判定为 yes、实际为
partial/failed 的行就是 adapter 缺陷；两者都为 no 的行是已知能力边界。

## 5. H200 测量合同

- GPU：锁频 H200；保存 UUID、SM 数、driver/toolkit、SM clock 与 lock state；
- 计时：CUPTI activity kernel duration，不使用 CUDA event；
- 完整 kernel：记录 warmup、sample count、mean、std、p50、p95；
- periodic II：改变真实 loop trip count，用 CUPTI kernel duration 做线性拟合，保存 slope、
  intercept、R² 和 sweep 点；
- model 与 measurement 必须引用同一 source revision、problem shape、kernel config 和
  compiled artifact digest。

## 6. 发布物

1. `tileops-kernel-static-inventory.json`：全库 kernel class 与 Op provenance；
2. `tileops-kernel-specialization-matrix.json`：已注册 concrete fixtures 的完整机器可读矩阵；
3. `tileops-kernel-profile-matrix-cn.md`：适合人工审阅的表格；
4. 每行引用的 public report、calibration evidence 与 CUPTI summary。

## 7. 全仓扫描执行纪律

扫描分成三个彼此不冒充的证据层：

1. 静态 kernel/Op inventory：覆盖 `src/tileops/{kernels,ops}`，给出 class 与发现关系；
2. 官方调用点 inventory：只解析 `tests/`、`benchmarks/`、`workloads/`，保存真实构造表达式；
3. dispatch observation：运行官方 smoke case，但在第一个真实 `Kernel.__call__` 边界停止，不执行
   TileLang kernel，并保存实际选择的 kernel class、config 与调用 tensor shape/dtype。

第三层只能证明“这个测试首先调度了该 kernel”，不能证明整个 Op 只有一个 kernel。只有与静态控制流和
`Op.iter_kernels()` 共同证明为单-kernel 的 case 才能进入本轮 numeric/CUPTI 矩阵；其余一律标成
`multi_kernel_or_unresolved`，不计算 Op 总时间。

扫描期只允许修改上述工具、fixture/evidence、disposition 和表格渲染。以下生产目录冻结：

```text
src/tilesight_for_tilelang/semantic_*
src/tilesight_for_tilelang/lowering/{topology,work,components,assembler}*
calibration matcher / TileSight backend
```

扫描发现的 partial、exception 或误差都进入问题并集；不得新增 kernel/Op 名称分支、改写 expected status、
放宽 completeness，或为单个 case 增加 cost 常数。扫描完成后先做共同根因分族和独立设计审查，再实施系统修改。
