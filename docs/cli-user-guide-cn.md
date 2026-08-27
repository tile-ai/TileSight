# 用户指南

> 适用版本：adapter package `0.2.x`、report schema `0.3`、worker protocol `1.0`。

本文说明如何把一个 TileLang kernel 交给 adapter、如何选择分析模式，以及如何判断结果是否可信。安装
TileLang、TileSight 和本项目的方法见仓库 [README](../README.md)。

## 1. 最小命令

```bash
tilesight-tilelang profile examples/kernels/gemm.py:build_kernel \
  --gpu h200 \
  --factory-args @examples/configs/gemm-h200-shape.json \
  --specialization @examples/configs/gemm-h200-schedule.json \
  --device 0
```

adapter 会在独立 worker 中完成：

```text
加载 FILE:FUNCTION
  -> 调用 factory
  -> kernel.get_tir(**specialization)
  -> 选择 PrimFunc
  -> semantic graph
  -> CUDA 编译与 physical extraction
  -> calibration/cost binding
  -> TileSight modeling
  -> AdapterProfileReport
```

CLI 只是 Python `profile(...)` 的进程隔离入口，不实现另一套分析逻辑。

## 2. Kernel 文件需要满足什么合同

命令形式是：

```text
tilesight-tilelang profile FILE:FUNCTION --gpu GPU [options]
```

`FUNCTION` 是可调用的 Python factory。它可以直接返回：

- 具有 `get_tir(...)` 的 TileLang kernel；
- 一个 PrimFunc；
- 一个只包含单个 PrimFunc 的 IRModule；
- 多 PrimFunc IRModule，此时必须配合 `--prim-func NAME`。

例子：

```python
def build_kernel(m: int, n: int, k: int):
    import tilelang
    import tilelang.language as T

    @tilelang.jit
    def kernel(A, B, block_M: int, block_N: int, block_K: int):
        ...

    return kernel
```

两类参数必须分开：

```text
factory_args
  -> build_kernel(m=..., n=..., k=...)

specialization
  -> kernel.get_tir(block_M=..., block_N=..., block_K=...)
```

adapter 不会根据变量名、文件名或 kernel family 猜测参数属于哪一层。

### 多 PrimFunc

factory 返回多 PrimFunc IRModule 时：

```bash
tilesight-tilelang profile kernels/grouped.py:build \
  --gpu h200 \
  --prim-func main_kernel
```

未指定时只允许“恰好一个 PrimFunc”的隐式选择。选择方式和 structural hash 会写入 provenance。

### 文件执行安全

用户文件按普通 Python 模块执行，顶层代码拥有当前用户的文件、网络和 GPU 权限。worker 用来隔离
TileLang/TVM FFI 全局状态，不是安全沙箱；只分析可信文件。

## 3. 参数参考

| 参数 | 含义 |
|---|---|
| `FILE:FUNCTION` | 按最后一个冒号分隔，兼容 Windows drive letter |
| `--factory-args JSON\|@FILE` | 传给 Python factory 的 object |
| `--specialization JSON\|@FILE` | 传给 `kernel.get_tir(...)` 的 object |
| `--prim-func NAME` | 多 PrimFunc 时选择 GlobalVar/global symbol |
| `--gpu NAME` | 选择 GPU profile、默认 target 和 calibration pack |
| `--target ARCH` | 覆盖 profile 的默认 target |
| `--device N` | 查询并校验实际 CUDA device |
| `--ir-only` | 跳过 CUDA 编译和 device query |
| `--calibration auto\|none\|PACK_ID` | 自动选择、禁用或指定 calibration pack |
| `--fallback-policy capacity\|strict` | 缺失 exact workload cost 时的策略 |
| `--compile-options JSON\|@FILE` | 传给 adapter compiler 的结构化选项 |
| `--cache-dir DIR` | verified compilation cache |
| `--artifact-dir DIR` | 保存 bounded worker log 等诊断产物 |
| `--format human\|json` | stdout 呈现格式 |
| `--output-file FILE` | 额外原子写入完整 JSON report |
| `--verbose` | 增加 human/stderr 诊断，不改变 report |

三个 JSON 参数必须是 JSON object，不接受 Python literal、YAML、NaN 或 Infinity。只有显式 `@FILE`
才表示从文件读取，不会因为字符串碰巧对应一个现有路径就改变含义。

`--ir-only` 与 `--device` 互斥，因为前者明确不产生或加载可查询的 CUDA function。

## 4. 常用模式

### 4.1 完整分析

```bash
tilesight-tilelang profile kernel.py:build \
  --gpu h200 \
  --device 0
```

依次请求 semantic、compile、physical、calibration、lowering 和 model。CUDA 编译在 worker 内完成，
用户不需要预先传入 generated CUDA 或 cubin。

### 4.2 只检查 IR 与 graph

```bash
tilesight-tilelang profile kernel.py:build \
  --gpu h200 \
  --ir-only \
  --format json
```

用于检查 census、decoded/opaque operations、dependency 和 periodic-region selection。physical 和完整
latency 阶段会明确 skipped/partial，不会伪造设备事实。

### 4.3 Capacity fallback

默认模式：

```bash
tilesight-tilelang profile kernel.py:build \
  --gpu h200 \
  --fallback-policy capacity
```

没有 exact workload calibration 的 phase 可以使用已注册的 resource-capacity bound。报告仍可能是
`complete`，但 cost coverage 会明确计入 `capacity_bound_count`。

### 4.4 Strict coverage

```bash
tilesight-tilelang profile kernel.py:build \
  --gpu h200 \
  --fallback-policy strict
```

任何必要 phase 无法得到允许的 cost 时，model 为 `partial` 且没有伪 timing。适合 CI coverage gate。

### 4.5 机器可读输出

```bash
tilesight-tilelang profile kernel.py:build \
  --gpu h200 \
  --format json \
  --output-file report.json
```

JSON stdout 和 `--output-file` 都是完整 report。worker stdout/stderr 不会混入 JSON。

## 5. Human 输出怎么读

典型摘要：

```text
status: complete
entry:  .../kernel.py:build -> kernel
target: h200 / sm_90a / device 0 (NVIDIA H200)
model:  model_feasible_order_envelope (physical attainability validated=false)
cost:   exact=2 mixed=1 capacity=3 unresolved=0
body:   best ... us | worst ... us
total:  best ... us | worst ... us
facts:  391028b03e21... | calibration h200-sm90a-1500mhz-v3
```

这几行分别回答：

1. 分析流程是否完整；
2. 实际选中了哪个 PrimFunc；
3. 编译和模型针对什么 GPU/target；
4. 输出是 model-feasible envelope 还是 fixed/realized estimate；
5. cost 证据质量；
6. kernel body 与含 launch/boundary 的 total scope；
7. 本次分析绑定的事实和 calibration 身份。

`complete` 不等于“所有 cost exact”，也不等于“当前编译 kernel 一定采用 model-best order”。

## 6. JSON report 结构

| 字段 | 内容 |
|---|---|
| `schema_version` | public report schema |
| `overall_status` | `complete`、`partial` 或 `failed` |
| `entry` | 文件、factory、PrimFunc 选择和 hash |
| `compilation` | target、generated source/binary hash、工具链与 cache 信息 |
| `device` | runtime GPU identity；未查询时为 null |
| `calibration` | pack、manifest、entry digest 和 fallback policy |
| `stages` | 每个边界的 requested/status/coverage/diagnostic |
| `census` | 已发现、decoded 和 opaque semantic structure |
| `plan` | semantic、schedule、physical、occupancy、binding 与 facts digest |
| `outcome` | estimate、order envelope、coverage、assumption 和 provenance |
| `analysis_provenance` | adapter 与所有上游版本及 artifact hash |

下游程序应读取结构化字段，不解析 human 文本或 exception message。

## 7. Cost coverage

顶层统计按 unique graph phase，而不是 full/tail wave 中的 phase instance 数：

- `exact_count`：所有已绑定 context 都使用 exact workload calibration；
- `mixed_evidence_count`：component 自身使用 mixed evidence，或不同 context 使用不同 fidelity；
- `capacity_bound_count`：所有 context 都只使用 resource-capacity bound；
- `synthetic_contract_count`：所有 context 都使用显式 synthetic contract；
- `unresolved_count`：至少一个 context 无法解析；它优先于其他分类。

例如 full wave exact、tail wave capacity 的同一 phase 计为 `mixed`，不会把 tail fallback 隐藏成 exact。
`by_wave` 和 `evaluation_counts` 保留逐 context 审计信息。

## 8. Estimate 的语义

`ProfileOutcome.model_semantics` 有三类：

- `model_feasible_order_envelope`：TileSight 在现有 dependency/resource constraints 下搜索合法顺序；
- `fixed_schedule_estimate`：输入已经提供固定 resource order；
- `structure_only`：只有结构，没有足够 timing 形成 latency。

公开结果不自动取 best/worst 中点。只有 report 明确包含 realized schedule 证据并设置
`physical_attainability_validated=true` 时，才能把对应 estimate 解释为已编译实现的执行顺序；否则
model-best 是模型内的乐观可行界。

## 9. 退出码与错误

| code | 含义 |
|---:|---|
| 0 | 合法 report，`overall_status=complete` |
| 1 | 合法 report，`overall_status=partial` |
| 2 | CLI/JSON 使用错误，worker 未启动 |
| 3 | 合法 report，`overall_status=failed` |
| 4 | worker、protocol、output-file 或 artifact-log 失败 |
| 130 | 用户中断 |

diagnostic 使用 adapter-owned code 和开放的 dotted boundary，例如：

```text
ENTRY_FILE_NOT_FOUND @tilelang.import
DEVICE_QUERY_FAILED @cuda.device_query
EXTERNAL_COMPONENT_FAILED @tilelang.compile
ARTIFACT_INVALID @tilesight.schedule
```

错误分类依赖 typed exception、结构化返回值和 artifact 后置条件，不匹配第三方 message。exception type
和有界 message 只作为 evidence。

如果 worker 已原子写下合法 report 后才在 FFI teardown 中异常退出，CLI 仍输出 report，但返回 4；
不会把 teardown failure 吞成成功。

## 10. Worker 日志

默认仅在失败或 `--verbose` 时向 stderr 展示最多 16 KiB 尾部，内存中最多保留 1 MiB。显式指定：

```bash
--artifact-dir artifacts/run-001
```

bounded raw log 会保存为 `cli-worker.log`。它可能包含源码打印、绝对路径和环境信息，应按敏感诊断产物
处理。日志永远不参与模型数值或错误分类。

## 11. Python API

推荐的文件级入口：

```python
from tilesight_for_tilelang import profile

report = profile(
    file="kernels/gemm.py",
    function="build_kernel",
    factory_args={"m": 128, "n": 4096, "k": 4096},
    specialization={"block_M": 128, "block_N": 128, "block_K": 32},
    gpu="h200",
    device=0,
    fallback_policy="capacity",
)
```

已有对象的集成入口：

```python
from tilesight_for_tilelang import profile_primfunc, profile_tilelang_kernel

profile_tilelang_kernel(kernel, gpu="h200", ...)
profile_primfunc(prim_func, ...)
```

CLI 不能传递 PrimFunc、custom registry、cost oracle 或 backend Python object；需要高级注入时使用低层
Python API。

### 11.1 稳定的包根目录

`tilesight_for_tilelang` 的稳定顶层接口刻意保持很小：

| 类别 | 名字 |
|---|---|
| 调用入口 | `profile`、`profile_tilelang_kernel`、`profile_primfunc` |
| 请求/结果类型 | `KernelEntry`、`AdapterProfileReport`、`ProfileOutcome`、`Diagnostic` |

`from tilesight_for_tilelang import *` 只包含这些名字。calibration、cost、graph、registry 等开发接口不在
包根目录汇总，调用方应从 `tilesight_for_tilelang.calibration`、`tilesight_for_tilelang.costs`、
`tilesight_for_tilelang.primitive_graph`、`tilesight_for_tilelang.workload_models` 等对应模块显式导入。

旧的顶层低层名字在 `0.2.x` 保留为兼容别名，访问时产生 `DeprecationWarning`；别名将在 `0.3.0` 移除，
对应子模块中的实现不会因此被移除。

## 12. 常见问题

### 找不到文件或 symbol

确认 `FILE:FUNCTION` 指向 Python factory，不是返回的 PrimFunc 名。PrimFunc 名由 `--prim-func` 指定。

### factory 参数不匹配

shape/构造参数放 `--factory-args`，调度 specialization 放 `--specialization`。adapter 使用 Python
signature 判断缺失参数，不通过 `TypeError` message 猜测。

### TileLang、TileSight 或 CUDA 不可用

确认它们在启动 CLI 的同一 Python 环境可导入。完整模式由 adapter 调用 TileLang 编译，不要求用户
提供外部 CUDA 产物，但机器必须具备工具链。只需查看 semantic graph 时使用 `--ir-only`。

### Device query 失败但 plan 中仍有 physical facts

generated CUDA 中恢复出的 block/thread-group/WGMMA 信息仍可保留，因此 report 可能是 partial。检查
`DEVICE_QUERY_FAILED @cuda.device_query`；source-derived facts 不等于 runtime device 已验证。

### complete 但 timing 与实测不一致

依次检查：

1. cost coverage 是否含 capacity/mixed；
2. calibration pack 的 GPU/clock/key 是否匹配；
3. `physical_attainability_validated` 是否为 false；
4. resource order 是否 unconstrained；
5. 是否存在 opaque op 或 partial physical binding。

不要用完整 kernel latency 回填单个 phase cost；应新增可迁移的 workload microbenchmark 或补充事实
extractor。

## 13. 版本关系

三个版本独立演进：

- package `0.2.x`：Python/wheel 功能版本；
- report schema `0.3`：`AdapterProfileReport` JSON 结构；
- worker protocol `1.0`：controller/worker request、文件和退出语义。

当前 controller 精确接受 schema `0.3` 和 protocol `1.0`，不未经验证地宣称兼容未来或旧 schema。
