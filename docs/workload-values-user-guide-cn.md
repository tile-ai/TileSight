# 当工作量依赖输入值时怎样分析

正式入口是 `profile_source_file()` 和 `profile_source_primfunc()`。本轮只增加输入值与工作量之间的解析，
不更换 TileSight 官方 H200 成本，不读取 CUDA、PTX、SASS 或二进制，也不执行目标 kernel。

## 1. 两种使用方式

默认不提供矩阵内容。构造参数、特化参数、TIR 常量和 tensor 元数据足以确定所需工作量时，直接分析。
例如通常不需要读取 GEMM 的 A/B 或 Attention 的 Q/K/V 内容。

若 `for i in range(lengths[0])` 的次数取决于输入内容，返回 `SOURCE_INPUT_REQUIRED`，列出所需外部输入。
用户补充实际输入值后，仍从同一个入口分析，不切换到另一套模型：

```python
from tilesight_for_tilelang.source_profile import profile_source_file

profile = profile_source_file(
    "kernel.py",
    function="build",
    factory_args={"capacity": 8192},
    input_values={"count": 8192},
    tilesight_source_root="/path/to/TileSight",
)
data = profile.payload()
print(data["results"]["kernel_body_latency"]["seconds"])
print(data["value_analysis"])
```

仓库中可运行的该类示例是 `tools/fixtures/workload-values-20260910/quantity_kernel.py`：

```sh
tilesight-tilelang-source tools/fixtures/workload-values-20260910/quantity_kernel.py:build \
  --input-values @tools/fixtures/workload-values-20260910/quantity-inputs.json \
  --output report.json --report-html report.html --report-tables tables
```

去掉 `--input-values` 会明确报告缺少 `count`，不会自动使用 capacity 代替。

## 2. 输入格式与身份

标量使用 JSON 数字或布尔值；tensor 内容可以展开或声明为全部相同：

```json
{
  "lengths": {"kind": "tensor", "shape": [3], "values": [1024, 2048, 1024]},
  "starts": {"kind": "uniform_tensor", "shape": [4, 8192], "value": 0}
}
```

`values` 是按行主序展开的一维列表。`uniform_tensor` 是用户对实际数据的明确声明，不是工具猜测。
入口名称必须唯一对应一个 PrimFunc 外部参数；内部立即转成参数位置或 buffer fact ID。
不能直接填写内部 workspace 的计数器。重复名称、形状冲突、类型冲突或非法值报 `SOURCE_INPUT_INVALID`。
输入描述会复制为独立记录；调用后修改原列表不会改变已经分析的输入快照。

如果 Python 名称与 TIR 名称不同，或几个标量参数在 TIR 中同名，可以显式指定参数位置：

```python
input_values = {
    "alpha_pre": {"kind": "scalar", "parameter_index": 5,
                  "dtype": "float32", "value": 0.1},
    "alpha_post": {"kind": "scalar", "parameter_index": 6,
                   "dtype": "float32", "value": 0.2},
}
```

`parameter_index` 是当前 **PrimFunc.params 从 0 开始的位置**，包括 buffer 和输出参数占据的位置；
不是 Python wrapper 的参数位置，也不是过滤输出后的调用位置。外层 `alpha_pre` 等只作记录标签，
不会额外绑定同名的 TIR 参数。描述中的四个字段必须齐全，位置必须指向标量，dtype 必须与 TIR 相同。
无歧义的旧名称输入仍可使用。名称输入、位置输入和运行参数若指向同一身份，数值必须一致，否则报错。

报告 `value_analysis.inputs` 保留标签、参数位置、TIR 名称、dtype、值及原始描述，后续工作量和访存查询
使用相同身份重建。位置不保证跨源码版本稳定：更新 kernel 后应核对签名；固定测例同时记录上游版本和 TIR 摘要。

`runtime_arguments` 是 `profile_source_primfunc()` 的已有可选接口，位置必须与 **PrimFunc 参数顺序**一致。
它提供 tensor 元数据以及实际标量；不是任意 Python wrapper 的 `forward()` 参数列表。
wrapper 可能插入输出、重排参数。没有明确映射时，扫描工具保存 wrapper 参数用于审计，但不将它们直接冒充 PrimFunc 参数。
不会通过“形状碰巧相同”或变量名称前后缀来补映射。

## 3. 工作流程与边界

```text
Python / TIR 原始事实
  → 按参数、定义、buffer、使用位置识别值
  → 查询循环次数、操作大小和必要的条件
  → 生成带依据的模型数量视图
  → 重新建立原有 schedule graph
  → Work / 访存与缓存请求 / 执行区域
  → TileSight 官方 H200 成本与 DAG 分析
  → 时间、数量表、依据和假设
```

| 组件 | 职责 | 不负责什么 |
| --- | --- | --- |
| `semantic_extractor` | 保存原始表达式、定义引用、参数身份、轴与维度表达式 | 不按 kernel 类别猜工作量 |
| `workload_values` | 在正确使用位置求值；跟踪必要的直接写入、已知分支和有限范围 | 不模拟任意 tensor 算法、原子执行顺序或复杂别名 |
| `source_value_analysis` | 统一更新模型视图中的 axis、loop、domain、buffer/access shape 和 launch；记录选择依据 | 不改写原始 TIR，不删掉实际 load/arithmetic 成本 |
| 原有 Work / 后端 | 从同一数量视图计算工作量，调用官方成本与调度 | 不重新按 `num_input` 等名称猜值 |
| 报告 | 展示同一输入和结果；输出 `workload_values` 表 | 不将静态估计写成实际执行事实 |

局部定义在定义位置求值，条件在条件入口求值，输入内容只表示入口时刻的状态。
后续写入不能继续使用旧入口值。不能证明的原子或循环状态保持未知；未知仅在阻塞所需数量时导致失败。
已经证明不执行的分支不应要求补值。

有明确有限上界时，采用已约定的最大工作量策略。例如 `min(state, 4096)` 可用于推导循环次数上界，
但不会把 state 的实际值改成 4096。有限循环的提前退出不用于缩减次数；报告明确这一假设。
这不是实测次数，也不保证是实际运行时间的严格上界。

只读外部值在不随线程或循环变化的地址上控制互斥工作时，必须得到明确选择，不能把两个分支串行相加。
既有合法完整场景的时间范围保留；默认结果选择较重的完整场景，并保留 `selected_scenario_id`。
线程分歧不等于整个 CTA 二选一，仍沿用明确记录的参与域与有限工作量策略。

## 4. 错误与报告

| code | 含义 | 用户下一步 |
| --- | --- | --- |
| `SOURCE_INPUT_REQUIRED` | 所需数量或统一分支条件缺少具体输入 | 按 `required_inputs` 提供外部值 |
| `SOURCE_INPUT_INVALID` | 输入身份、格式、shape 或 dtype 冲突 | 修正输入；不要填写内部状态 |
| `SOURCE_VALUE_UNSUPPORTED` | 输入充分后仍无法解释所需值，或旧事实缺少必要身份 | 保留错误依据；需扩充解析或重新提取，不自动填默认数 |

Python 抛 `SourceValueError`，可调用其 `payload()`。CLI 将相同 code、boundary 和 details 写入报告并返回非零。
该类型在 `tilesight_for_tilelang.workload_values` 中导出。CLI 的非法 `--input-values` JSON 也使用输入错误码。

`value_analysis` 包含原始/模型 digest、具体输入、每次数量投影的 fact/region/表达式 ID、原值、选定值、
上下界、依据、涉及的外部输入及选择策略。原始 SourceDAG 另保存在 `original_source_dag`，
正式下游消费的是 `source_dag` 模型视图。保存完整可重放语义包时，应同时保存这两者的 bundle。
HTML/表单中的 `workload_values` 表和假设列表使用同一记录。

旧 `SourceSemanticIndex` 未版本化事实的低层兼容求值暂时保留，供历史包与显式低层调用使用；
不参与带 `workload_value_schema=1` 的正式 profile 状态解析。扩大复杂状态、布局和任意逐轮分支分析属于后续工作，
不以本轮代表测例通过宣称全仓所有动态情况均已解决。
