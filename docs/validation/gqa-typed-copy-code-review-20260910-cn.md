# Typed copy 转换补齐：独立实现审阅

日期：2026-09-10。独立 session：`review_gqa_stage1_design`。

## 结论

**CODE PASS：两个首轮问题已关闭，最终定向测试、fresh入口及冻结回归证据核对通过。**

核心实现与已审设计一致。本结论仅验收通用typed-copy转换成本补齐，不宣称GQA总时间低估已解决。
本次审阅未修改产品代码、未调整 grid/residency、未运行 CUPTI 或另一套完整模型重放。

## 范围与独立验证

以当前 git diff 中的三个产品文件为审阅范围：`lowering/work.py`、
`lowering/transfer_contracts.py`、`backends/tilesight_h200/operation_costs.py`，
以及新增 `tests/test_typed_copy_conversion.py`。
未把仓库内其他工具、实验或报告修改纳入本次新增实现。

本地 Python 3.14，显式 `PYTHONPATH=src`、固定 `TILESIGHT_SOURCE_ROOT=../TileSight_author`：

```text
python -m pytest -q tests/test_typed_copy_conversion.py
16 passed in 2.87s
```

首次未设置 PYTHONPATH 时命中了另一 checkout 的已安装包，导致 collection error；
显式指定本仓后通过。这个环境问题没有通过修改产品或跳过测试掩盖。

## 首轮阻断 1（已关闭）：任意 memory 工作可被误判为 numeric copy

`semantic_kind_to_work_kind` 将 `copy` 和 `memory` 都路由至 `_transfer`。
新增转换分支只检查读写数、dtype、TMA 标志和元素量，未检查已证明的 numeric-copy 语义。

独立 CPU 最小复现：沿用新增测试的两个访问，将 operation.kind 从 copy 改为 memory，
调用相同 `_transfer`，仍得到：

```text
compute.status = complete
CopyConversion(float32, float16, base_elements=8192, ...)
```

这与设计“不能仅根据两个不同dtype的memory access断言数值转换”冲突。
最小修正是限定已登记的 typed numeric-copy 语义（当前可以是已解码的 kind=copy）；
未知 memory 的不等dtype读写不能新增complete cast。保留访问分面，并明确 unsupported/incomplete。
无需引入 kernel family 或一套新的模型注册系统。增加一个对应反例即可。

修订后已要求 operation.kind=copy，泛化 memory 的不同dtype访问保持 unsupported，
不再自动变为numeric cast；新增对应反例。

## 首轮阻断 2（已关闭）：storage dtype 被 issue-equivalent 别名改写

新官方绑定对源和目的 storage dtype 都调用 `_DTypeProjector.canonical`，
而该函数不仅处理拼写，还将 int8/int16/int64 等映射到 int32 issue class。

独立调用官方 binder 的 FP32→int8 例子得到：

```text
conversion.destination_dtype = int8
official result.storage_dtype = int32
official scalar issue dtype   = int32
```

issue dtype 使用 int32 proxy 可以接受且应报告，但结果存储类型不能因此从1字节改为4字节。
源存储类型也有同样风险。这会让提交给 TileSight 的语义规格与真实访问事实矛盾，
即使当前compute-only resolver暂时不消费storage字宽，仍违反已冻结的接口合同。

最小修正：storage 只做词法规范化；单独计算 issue dtype 并应用既有宽度proxy。
保留两端 storage dtype，分别记录 issue projection 的证据。
增加至少一个窄整数源或目的转换测试，验证 storage 不变而 issue class 可投影。

修订后两端 storage 使用 `allow_issue_equivalent=False`，单独 `copy.issue` 应用能力映射；
FP32→int8 保留官方 result.storage_dtype=int8，issue dtype=int32 且记录投影证据。
没有改变既有其他工作类型的默认 dtype 策略。

## 已核对正确的部分

- `CopyConversion` 是冻结的小型记录；唯一属性键与版本在 transfer_contracts 中集中定义。
- logical_elements 由 base_elements×execution_multiplier 派生，没有第二份可变总计数。
- `_with_execution_count` 对 transfer conversion 乘入额外执行次数，原始访问字节同步保留。
- 官方 binder 直接消费最终转换数，拒绝再次携带非1 official_repetitions。
- 单次 FP32→FP16 的8192元素对应32768/16384字节，没有按最大字节数除目标宽度翻倍。
- 未求清的source shape不会直接用peer footprint补成转换元素数；access可以保留complete。
- 相同storage dtype不新增conversion；显式TMA不能假装完成dtype转换。
- semantic FLOPs=0、issue weight=1、目标dtype issue政策已实现。
- 官方绑定保留generic CUDA proxy、capacity来源和无专用转换定标的结构化证据；
  phase confidence即使fallback=none也明确为low。
- 零元素转换返回not_applicable，不构造空resource的complete Timing。
- compute binder不新增访存byte计费；现有memory owner与OpGroup组合代码未修改。

## 最终验证与独立复核

独立重跑最终 `tests/test_typed_copy_conversion.py`：**19 passed in 2.96s**。
不同rank同元素数已覆盖；执行乘数测试同时检查lifted periodic轴下返回原Work，
不再次乘循环次数。其余74项相关测试记录由主session提供，本审阅未重复整套模型运行。

逐项读取 `artifacts/gqa-typed-copy-20260910/summary.json` 和真实输出，确认：

- 三组GQA均恰好6个静态转换phase改变compute服务，显式图拓扑未改变。
- 每个binding的count等于base_elements×execution_multiplier，semantic FLOPs=0。
- 独立复算 `count / capacity_per_s × per_sm_scale` 与记录的service一致。
- 每个组合Timing中的resource名称唯一；CUDA由operation拥有，SMEM由memory拥有。
- 8192元素的cast是24.313243845 ns CUDA service，fragment→fragment没有新增SMEM。
- 4096元素的输出cast是12.156621923 ns CUDA service，保留44.100075733 ns SMEM服务；
  completion仍为两者最大值，未把字节在compute端再计一次。

最终边界修复后的 `final/result-8192/profile.json` 与此前8192重算相比：
`results`、operation_cost、memory_cost、phase_timings、source_work、timing_instances逐对象一致。
完整periodic/native对象因来源identity/digest变化并非逐对象完全相同；报告没有将其冒充全字段一致。
16384/softcap使用边界修复前的本轮重算，最终另跑8192确认；这两项边界修复由
generic-memory与FP32→int8反例验证，三组GQA均为FP32→FP16 typed copy。该验证范围已经明确披露。

### 五例冻结回归

独立验证每例baseline SHA-256对应 `gqa-dense-ws-20260910/stage1-regression-v3`，并实际比较JSON：

- TopK、reduction、ReLU、GEMM四例完整periodic/native对象相同。
- 旧GQA periodic对象相同，native完整时间由563.404611711 µs变为575.852992559 µs。
- 独立计算差值为12.448380849 µs，与
  `4096 / 49417237000000 × (132/0.9) × 128 × 8` 秒严格对应（浮点舍入范围内）。
- 原始严格相等gate的失败及 `native_unchanged=false` 保留。这是事先允许的漏计补齐影响，
  不是无来源回退；没有刷新旧基线来把结果改绿。

### 发布证据

便携归档 `docs/manifests/gqa-typed-copy-correction-20260910.tar.gz` 的SHA-256独立核对为：
`beb2fe99b7d6cdd14b69fa5a9b49d5edde0dc0b85937feb0fd1752517c81ddf9`。
在不解包覆盖工作树的情况下，读取其嵌套最终源码归档，对168个Python文件逐字节比较：
全部存在、零失配（167个产品文件与1个入口工具）。

最终结论需明确区分：转换语义与cost漏项修复通过，不等于GQA总误差已到10%以内。
frequency、occupancy、resource-bound与构造性并发排程仍属于其他方案。
