# Phase 6：核心错误合同、CLI 与三类文件入口回归设计

> 状态：v0.4 已按设计实施，等待 Claude 实现审计。实现证据见
> [`phase6-implementation-audit-cn.md`](phase6-implementation-audit-cn.md)。
>
> v0.3 审计记录：[phase6-design-audit-response-cn.md](phase6-design-audit-response-cn.md)。该审计已通过
> v0.3；本文 v0.4 的增量调整仍待复审。
>
> 前置条件：Phase 0–5 已完成。Python 公共入口 `profile(file=..., function=...)`、内部
> TileLang 编译、统一事实、workload component、calibration/cost composition 和 TileSight
> backend 已存在。本阶段分成三个独立交付单元：6A 收紧公开 Python API 的错误合同；6B 只增加
> CLI 控制层和输出合同；6C 增加三类文件入口 gate。三者分别验收、分别提交，CLI 不借机改写分析逻辑。

## 1. 目标

普通用户应能从 shell 直接分析一个明确指定的 TileLang kernel：

```bash
tilesight-tilelang profile examples/official_gemm_kernel.py:build_kernel \
  --gpu h200 \
  --factory-args '@gemm-shape.json' \
  --specialization '@gemm-schedule.json'
```

Phase 6 需要完成：

1. 6A：为公开 Python API 冻结稳定、可审计且不依赖第三方错误文案的错误合同；
2. 6B：一个可由 wheel 安装的稳定 console entry point；
3. 6B：`file:function`、factory 参数、specialization、GPU、编译和 calibration 参数的明确边界；
4. 6B：可供人阅读的摘要和可供程序消费的完整 JSON；
5. 6B：CLI stdout、外部组件日志、worker 原子报告、退出码和 output-file 的稳定合同；
6. 6C：GEMM、elementwise/reduction、softcap Attention 三类真实 TileLang 文件入口回归；
7. 6C：quickstart、migration 和 troubleshooting；
8. 全过程继续诚实表达 fidelity、物理事实缺口和 realized-order coverage。

## 2. 非目标

本阶段明确不做：

- 不运行 microbenchmark，也不把 calibration 做成每次 profile 的自检；
- 不按文件名、函数名或 whole-kernel family 路由；
- 不修补 GEMM 约 5–6 us 的 startup/drain/boundary 缺口；
- 不把 model-best 自动声明为当前 TileLang 实现可达；
- 不在 CLI 中加入 Attention/FA 专用 frontend；
- 不在本阶段迁移 QK/PV/softmax calibration 到 v2 component pack；
- 不要求自动恢复 Attention 双 consumer-WG realized order，只要求 coverage 如实输出；
- 不执行 TileOps 全仓 census；
- 不提供不可信 Python 文件的安全沙箱；
- 不加入 `gpu=auto`、MIG 自动识别或多机调度；
- 不暴露任意 Python 对象、custom registry 或 custom backend 的 CLI 反序列化入口。
- 6A 不改变 graph、cost、scheduling 或 latency 计算语义，只统一错误边界、产物验证和状态传播；
- 6B 不修改 semantic extraction、KernelPlan、workload component、calibration composition 或
  TileSight backend；发现核心问题时回到 6A 单独修复和验收；
- 6C 不为让回归通过而在 specimen 或 CLI 中加入 family-specific patch。

## 3. 核心设计原则

### 3.1 CLI 只做控制和呈现

CLI 最终仍调用：

```python
tilesight_for_tilelang.profile(
    file=...,
    function=...,
    factory_args=...,
    specialization=...,
    gpu=...,
    ...,
)
```

它不能重新实现 entry resolution、PrimFunc 选择、编译、facts、component matching 或
TileSight lowering。CLI 只是公开 Python API 的 shell/worker 入口；同一输入得到相同
`AdapterProfileReport` 是这一单路径设计的结果，而不是两套实现事后对齐的要求。

6B 的生产代码改动范围原则上限制为 `cli*.py`、console entry point 和必要的 package export；示例、
测试和文档另计。如果实现 CLI 时发现必须修改 `api.py`、decoder、compiler、physical extractor、cost
或 backend，立即停止 6B，将问题登记为 6A/core follow-up，不在 CLI commit 中混改。

### 3.2 completeness 与 fidelity 必须并列展示

`AdapterProfileReport.overall_status` 表示请求的分析阶段是否完成；cost fidelity 保存在
`outcome.coverage.cost`：

```text
overall_status = complete
cost fidelity  = capacity_bound
```

这是合法组合，表示模型成功给出了 capacity-bound estimate，不表示已经用 exact workload
calibration 验证。CLI 人类摘要必须在状态旁显示 exact/mixed/capacity/unresolved 数量，不能只输出
一个绿色的 `complete`。

### 3.3 CLI stdout 是最终用户输出，不是 worker 通信协议

- human 格式：stdout 只包含最终摘要；
- JSON 格式：stdout 只包含一个完整 `AdapterProfileReport` JSON；
- 进度、worker 日志和致命错误只进入 stderr；
- 用户 kernel 的顶层 `print`、TileLang/TVM 编译日志不能污染 stdout；
- `--verbose` 不改变 JSON schema 或数值，只影响 stderr 日志和 human 摘要详细度。

这里的 stdout 指 CLI controller 面向用户的最终输出。Controller 与 worker 之间只通过
versioned request 文件和原子 `report.json` 传递机器数据，绝不从 worker stdout 中提取 JSON。
worker stdout/stderr 都是不可信、不透明日志：可以有界捕获以便排障，但不能参与错误分类、
状态推断或模型计算。

### 3.4 CLI 默认子进程隔离，但不是安全沙箱

CLI controller 不直接 import 用户文件；每次 `profile` 在一个短生命周期 worker 中执行。原因是：

- TileLang/TVM 模块顶层状态和 FFI 析构应隔离；
- 某些 TileLang v0.1.12 进程在结果写完后可能于 FFI teardown 异常退出；
- 用户文件及外部组件的 stdout/stderr 可以被 worker 捕获为不透明日志，不污染 CLI JSON；
- 后续 batch/census 可以复用 versioned worker protocol。

这只是故障和状态隔离，不是权限、文件系统、网络或代码执行沙箱。CLI 只支持用户信任的本地代码。
交互式 Python `profile(...)` 保持当前进程内语义，不偷偷创建 worker。

## 4. 用户接口

### 4.1 命令形式

```text
tilesight-tilelang profile FILE:FUNCTION --gpu GPU [options]
```

`FILE:FUNCTION` 按最后一个 `:` 分隔，以兼容 Windows drive letter；`FUNCTION` 可以是 dotted
symbol，例如 `KernelFactory.build`。CLI 不扫描文件中的其他函数。

建议的完整首版参数：

```text
Entry
  FILE:FUNCTION                  必填
  --factory-args JSON|@FILE      默认 {}
  --specialization JSON|@FILE    默认 {}
  --prim-func NAME               多 PrimFunc 时必填
  --source-root PATH

Target / execution
  --gpu NAME                     必填，例如 h200
  --target ARCH                  可选，默认来自 GPUProfile
  --ir-only
  --device ORDINAL               与 --ir-only 互斥

Calibration / compilation
  --calibration auto|none|PACK_ID  默认 auto
  --fallback-policy capacity|strict 默认 capacity
  --compile-options JSON|@FILE
  --cache-dir PATH
  --artifact-dir PATH

Output
  --format human|json            默认 human，不根据 TTY 偷偷切换
  --output-file PATH             额外原子写入完整 report JSON
  --verbose
```

首版不提供 `--model-backend` 和 `--workload-component`。当前只有一个稳定默认 backend；第三方
registry/对象注入继续留在 Python API。等存在两个经过 gate 的 backend 后再冻结 CLI 选择语义。

### 4.2 JSON 参数

`--factory-args`、`--specialization` 和 `--compile-options` 只接受 JSON object：

```bash
--factory-args '{"m":128,"n":16896,"k":8192}'
--specialization '@configs/gemm-h200.json'
```

规则：

- `@FILE` 明确表示从 UTF-8 JSON 文件读取；不使用“文件存在则当路径”的猜测；
- 顶层必须是 object，array/scalar/null 拒绝；
- 不接受 Python literal、YAML、`eval`、环境变量展开或 dotted assignment；
- factory 与 specialization 是两个独立 object，同名 key 不合并；
- 解析后的值必须满足 canonical JSON，不允许 NaN/Infinity 或 runtime object；
- request/provenance 保存 content hash，不在默认 human 摘要回显完整参数值。

### 4.3 参数冲突

CLI 在启动 worker 前拒绝：

- `--ir-only` 与 `--device` 同时出现；
- 缺少 `--gpu`；
- `FILE:FUNCTION` 缺少任一部分；
- JSON 不是 object 或无法解析；
- `--calibration none` 与一个显式 pack 同时出现（首版只有单值，因此自然避免）；
- `--output-file` 指向目录；
- `--source-root` 无法包含目标 file 时给 warning，但仍由 EntryLoader 做最终 provenance 决策。

Factory 签名、symbol 和 PrimFunc 错误仍由现有 EntryLoader 产生稳定 diagnostic，CLI 不复制检查。

## 5. 进程与 worker protocol

### 5.1 组件划分

```text
console script
    -> cli.py:main
       parse/validate request
       render progress on stderr if TTY
       launch isolated worker and drain its stdout/stderr as opaque bytes
       read atomic report
       render human or JSON
       choose exit code

python -m tilesight_for_tilelang.cli_worker
       read versioned request JSON
       call public profile(...)
       atomically write AdapterProfileReport JSON
```

拟新增文件：

- `cli_contracts.py`：`CliProfileRequest` 与 worker protocol version；
- `cli.py`：公开 parser/controller/exit policy；
- `cli_worker.py`：内部 worker，不作为稳定用户入口；
- `cli_render.py`：无副作用的 human/JSON renderer；
- `pyproject.toml`：`tilesight-tilelang = tilesight_for_tilelang.cli:main`。

### 5.2 为什么 request 走临时 JSON 文件

Controller 使用当前 `sys.executable` 启动 module worker，通过私有临时目录传递：

```text
request.json
report.json.tmp -> atomic rename -> report.json
failure.json.tmp -> atomic rename -> failure.json  # 仅未形成 report 的已捕获致命错误
worker.log                                       # 可选、有界、不参与协议
```

不把大段 JSON 拼进 shell command，避免 shell quoting、命令长度和参数泄露；`subprocess` 必须使用
argv list，禁止 `shell=True`。Worker request 含 schema version，未知 major version 直接拒绝。
`report.json` 是唯一成功数据通道；controller 绝不尝试从 worker stdout/stderr 恢复 report。

### 5.3 worker 退出组合

| worker 状态 | report 原子文件 | CLI 行为 |
|---|---|---|
| exit 0 | 存在且合法 | 正常输出 report |
| exit 0 | 缺失/损坏 | protocol failure，不输出伪 report |
| 非 0 | 不存在 | worker failure；stderr 给诊断/日志尾部 |
| 非 0 | 存在且合法 | 仍输出可审计 report，但 stderr 明示异常，返回 worker-failure exit code |

最后一种覆盖“结果已安全落盘、FFI teardown 后异常”的情况。CLI 不把异常退出吞成成功，也不丢弃
已经生成的分析报告。Controller 在 OS 文件描述符层合并并持续 drain worker stdout/stderr，保留固定
字节上限的 tail，避免 native library 输出绕过 Python redirect，也避免管道阻塞和无限日志耗尽磁盘。
临时 worker log 默认删除；`--verbose` 且 stderr 为 TTY 时可重放，失败时无论 TTY 与否最多输出有界
尾部。指定 `artifact_dir` 时可显式持久保存有上限的日志并标记 truncation；默认不把任意用户输出写入
report。日志可能包含用户路径、源码输出和环境信息，文档必须提示其敏感性。

### 5.4 错误判断不依赖日志文本

系统不能扫描完整 run 的 stdout/stderr，也不能用 `nvcc not found`、Python traceback 格式或
TileSight 文案匹配来决定控制流。错误判断只依赖：

1. CLI 已验证的输入合同；
2. Python 调用是否返回或抛出异常；
3. worker 退出状态；
4. 预期结构化产物是否存在并通过 schema/不变量验证；
5. 已知且稳定的 typed exception（若外部库明确提供）。

第三方异常类型和 message 可以有界保存为 diagnostic evidence，traceback 只进入 worker log；它们都不是
稳定 error code。当前 compiler 中按异常字符串猜测 CUDA 环境问题的逻辑只能作为 suggestion hint，不能
继续决定 category、stage status 或 exit code。

### 5.5 边界拥有错误翻译责任

公开 report 中的 error code 由 adapter 拥有，不复制 TileLang、TVM、CUDA 或 TileSight 的错误分类。
保留现有具体 code，并增加少量兜底类别：

```text
USER_INPUT_INVALID
EXTERNAL_COMPONENT_FAILED
ENVIRONMENT_UNAVAILABLE
UNSUPPORTED_STRUCTURE
ARTIFACT_INVALID
INTERNAL_INVARIANT_VIOLATION
RESOURCE_EXHAUSTED
WORKER_TERMINATED
```

`RESOURCE_EXHAUSTED` 只用于可确认的 `MemoryError`、明确的 CUDA OOM、磁盘写入 `ENOSPC` 等资源错误。
本阶段没有 timeout 机制，因此不把 timeout 塞入该 code；SIGKILL/异常退出本身也不能证明 OOM，未知原因仍
使用 `WORKER_TERMINATED`。

`Diagnostic` 增加可选的稳定 `boundary: str | None` 字段，用来说明异常穿过的调用边界，而不武断声称
根因归属。它是可扩展的 dotted namespace，不是封闭 `Literal`/enum；已发布名称不能随意改名：

```text
tilelang.import
tilelang.get_tir
tvm.semantic_decode
tilelang.compile
cuda.device_query
tilesight.lower
tilesight.schedule
adapter.cost_resolve
```

例如 TileLang 编译抛出未知异常时，adapter 稳定报告
`EXTERNAL_COMPONENT_FAILED + boundary=tilelang.compile`；原异常类型和 message 只进入 `details`。
外部版本改变 message 不得改变主要 code 和 stage status。

边界只捕获自己能正确翻译的异常，不使用遍布全仓的 `except Exception: continue`：

- entry/semantic 失败且没有可信 graph：停止后续分析，形成 `overall_status=failed`；
- compile/physical 失败但 semantic graph 完整：保留事实并按安全路径继续，形成 partial；
- calibration 缺项：依据 strict/capacity policy 形成 unresolved 或显式 fallback；
- 未支持 IR：保留 opaque node、拓扑和 coverage，不伪装成内部错误；
- schema 冲突、registry 歧义和内部不变量破坏：禁止 fallback，不输出伪造预测。

`Diagnostic.severity` 描述单条问题，`StageResult.status` 描述阶段完成度，两者不能互相猜测；
`overall_status` 继续由 requested stage status 汇总。Phase 6 必须审计现有状态传播，尤其修正“显式请求
device query 但查询失败，只产生 warning 而 physical stage 仍显示 complete”之类的不一致。

代码基线核对结果：compile 失败时当前实现已经保留 SemanticPlan，将 compilation/physical 标为 failed，
并由 requested-stage 汇总得到 `overall_status=partial`；6A 对此只补回归测试，不重复“修复”。已确认需要
修正的是显式 device query 失败仍可能得到 physical complete。其余边界先由 fault injection 证明现状，
没有失败证据就不为了统一风格重写。

首轮边界矩阵冻结为：

| 边界 | 可结构化的失败 | report/stage 行为 | 是否继续 |
|---|---|---|---|
| CLI parse/validate | 参数、JSON、互斥项错误 | 不启动 worker，stdout 空，exit 2 | 否 |
| `tilelang.import/get_tir` | 文件、symbol、factory、PrimFunc 错误 | entry failed，形成合法 report | 否 |
| `tvm.semantic_decode` | 未支持节点 | opaque + coverage/diagnostic | 是 |
| `tvm.semantic_decode` | decoder 异常或 graph 不变量失败 | semantic failed；无可信 graph | 否 |
| `tilelang.compile` | typed/preflight 环境错误或未知编译异常 | compilation failed，保留 SemanticPlan | 仅走安全降级路径 |
| physical extraction | generated source 缺失或 extractor 异常 | failed/partial + evidence/coverage | 仅保留已验证事实 |
| `cuda.device_query` | 显式请求但设备不存在/不可查询 | physical partial + error；保留 source-derived facts | 是 |
| calibration | pack 缺失、无匹配项 | strict unresolved；capacity 显式 fallback | 是 |
| `tilesight.lower/schedule` | unsupported 或 solver 异常 | lowering/model partial/incomplete，保留 plan | 是，不伪造 timing |
| adapter schema/registry | digest、歧义、内部不变量错误 | 不 fallback；若无法形成 report 则 failure protocol | 否 |
| worker process | segfault、abort、OOM、teardown crash | 按 report 是否已原子落盘执行 5.3 矩阵 | 否 |

`ENVIRONMENT_UNAVAILABLE` 只能来自明确 preflight（例如可执行文件/库/设备可查询性）或第三方稳定 typed
exception；无法可靠归类的异常使用 `EXTERNAL_COMPONENT_FAILED`，不能靠 message 猜成环境问题。

### 5.6 每个边界必须验证后置产物

“没有抛异常”不等于成功。首轮最小后置条件冻结为：

| 边界 | 必须成立的事实 |
|---|---|
| entry/get_tir | 选中的对象是 PrimFunc；多 PrimFunc 时选择结果与请求的 key/global symbol 一致 |
| semantic decode | node id 唯一；edge/region/carry/buffer 引用无 dangling reference；入口输出可达 |
| compile | 生成非空且可识别的 device source；已提供的 target/provenance 与 request 不矛盾；hash 可重算 |
| physical extraction | 每个 physical fact 都带 evidence/provenance；pattern version 与 source/backend 适用 |
| calibration resolve | manifest/payload digest、schema、target applicability 与选中 entry 一致 |
| TileSight schedule | schedule 节点属于输入 graph；非空 modeled work 的 II 为 finite 且大于 0 |
| report protocol | schema version 支持；JSON 可反序列化；stage 唯一；overall status 可由 stages 重算 |

验证规则面向我们的合同和可观察事实，不写死某个版本的实现字段。例如 PrimFunc 不一定暴露统一的
`func.name`，compile 也不保证每个版本都返回同形态 metadata；validator 应先判断 capability，再验证已声明
信息的一致性。缺失可选证据形成 coverage gap，明确声明却互相矛盾才是 `ARTIFACT_INVALID`。

后置条件不成立统一报告 `ARTIFACT_INVALID`，不需要阅读外部组件打印了什么。

### 5.7 顶层 worker failure 文件

若公开 `profile(...)` 已按合同返回，无论 report 是 complete、partial 还是 failed，worker 都原子写
`report.json`。若异常穿过所有高层边界、导致无法形成合法 `AdapterProfileReport`，worker 顶层只负责：

1. 原子写一个私有、versioned `failure.json`，包含 code、boundary、exception type 和有界 message；
2. 返回非零；
3. 不把 `failure.json` 冒充公开 report，也不把 traceback 写进 CLI JSON stdout。

segfault、abort、OOM kill 等可能来不及写 `failure.json`；controller 仍可由非零退出、缺失 report 和
日志 tail 稳定归类为 `WORKER_TERMINATED`。`KeyboardInterrupt` 单独映射为 130。

## 6. 输出合同

### 6.1 JSON

`--format json` 输出现有 `AdapterProfileReport` 的 deterministic JSON，不新增 CLI wrapper：

```json
{
  "schema_version": "0.3",
  "overall_status": "complete",
  "entry": {"prim_func_name": "main"},
  "stages": [],
  "plan": {},
  "outcome": {},
  "calibration": {},
  "analysis_provenance": {}
}
```

理由：Python API、output-file 和 stdout 使用同一个报告 schema，避免同一次分析产生两套顶层合同。
若 CLI 自己在 report 构造前失败，stdout 为空，diagnostic 写 stderr，退出码非零；不能输出一个看似
`AdapterProfileReport` 的半真 wrapper。

JSON 使用 UTF-8、sorted keys、2-space indent、文件末尾一个换行。任何用户/库日志不得混入。

### 6.2 human 摘要

默认摘要建议为：

```text
status: complete
entry:  examples/official_gemm_kernel.py:build_kernel -> main
target: h200 / sm_90a / device not queried
model:  model_feasible_order_envelope (physical attainability not validated)
cost:   exact=2 mixed=1 capacity=3 unresolved=0
body:   best 99.437 us | worst 99.437 us
total:  best 101.437 us | worst 101.437 us
facts:  0e04bf04... | calibration h200-sm90a-1500mhz-v2
```

约束：

- 不输出 best/worst 中点；
- envelope 不退化时同时显示 best/worst；
- `physical_attainability_validated=false` 必须可见；
- capacity-bound 即使 `overall_status=complete` 也必须可见；
- failed/partial 时首先显示失败 stage 和 diagnostic code；
- 默认只展示 warning/error，`--verbose` 才展示 info、逐 stage duration、完整 digest 和 coverage；
- 时间统一以人类适合的 ns/us/ms 显示，JSON 永远保存 SI 单位原值。

### 6.3 output file

`--output-file PATH` 始终额外写入完整 report JSON，与 stdout format 相互独立：

- human + output-file：stdout 摘要，文件为 JSON；
- json + output-file：stdout 与文件包含语义相同的 JSON；
- 使用同目录临时文件和 atomic replace，避免中断留下半个 JSON；
- 只有 worker 已产生合法 report 才写目标文件；
- 显式指定已存在文件视为授权覆盖，但覆盖必须原子化；
- 不支持 `--output-file -`，stdout 已由 `--format` 控制。

## 7. 退出码

建议冻结：

| code | 含义 |
|---:|---|
| 0 | 得到 report 且 `overall_status=complete` |
| 1 | 得到 report 且 `overall_status=partial` |
| 2 | CLI usage/argument error，由 argparse 使用 |
| 3 | 得到 report 且 `overall_status=failed` |
| 4 | worker/protocol/internal failure；即使 teardown 前已得到 report 也不冒充成功 |
| 130 | 用户 `KeyboardInterrupt` |

退出码表达 completeness，不表达 fidelity。因此 `complete + capacity-bound` 返回 0，但 human 摘要和
JSON coverage 必须明确标记 capacity-bound；需要 exact-only 自动化时使用
`--fallback-policy strict`，缺少必要 cost 将产生 partial/exit 1。

## 8. 三类 vertical regression

### 8.1 共享原则

三个 specimen 都应成为 import-safe 的独立文件，不再从带 argparse/CUPTI 副作用的实验脚本导入。
每个文件只定义 kernel factory，不在模块顶层执行 profile、分配 GPU、打印或解析命令行。

每类 case 分三层 gate：

1. 本地 entry/`ir_only`：验证 file:function、参数命名空间、semantic graph 和 JSON；
2. 183 compile/device：验证内部 CUDA 编译、physical extraction、device identity 和完整 provenance；
3. model contract：根据当前 calibration coverage 验证 exact/capacity/incomplete 的真实状态。

CLI gate 不在每次运行中执行 CUPTI；已保存的 CUPTI artifact 继续用于模型数值回归。

### 8.2 GEMM

入口：

```text
examples/official_gemm_kernel.py:build_kernel
factory_args = {m, n, k}
specialization = {block_M, block_N, block_K, num_stages, thread_num,
                  enable_rasteration}
```

183 验收：

- entry、semantic、compilation、physical、calibration、lowering、model stages 完整；
- generated CUDA 恢复 256-thread CTA、producer/consumer WG、WGMMA SS 和 occupancy=1；
- WGMMA chain、TMA bundle、tensor capacity 三个 component exact match v2；
- report 可追溯 facts/component/manifest/payload digest；
- K=8192 保留 Phase 5 的 99.437 us model body / 105.019 us CUPTI gate；
- CLI JSON 与直接 Python `profile(...)` 的 report 在排除 timestamp/duration 后结构等价。

### 8.3 Elementwise/reduction

新增 import-safe specimen，语义保持现有验证 kernel：copy -> tanh/scale -> row reduce-max -> store。

验收：

- semantic census 为 4 个已解码组件，无 opaque/unknown；
- graph 包含 elementwise 与 reduction primitive，不借用 GEMM/Attention classifier；
- finite CTA body 能由 generic DAG backend 调度；
- capacity policy 下允许 `complete + capacity-bound`，摘要必须明确 exact=0；
- strict policy 下缺少 exact primitive calibration 时返回 partial，而不是填默认 ns；
- compile/device 路径输出 physical facts 和 provenance；数值不宣称 CUPTI-accurate。

### 8.4 Softcap Attention

从现有 `analyze_tilelang_softcap_attention_plan.py` 提取无副作用 factory，保留：QK GEMM、softcap
`divide -> tanh -> multiply`、online softmax、PV GEMM 和 KV periodic loop。

验收：

- semantic 23/23 decode，softcap 只增加局部 primitive/edges；
- 自动恢复 KV periodic region、carry、buffer lifetime 和 SS/RS physical fingerprints；
- 不输出 whole-kernel Attention classification；
- 当前自动路径若未恢复双 consumer-WG realized actor/order，必须显示
  `resource_order_status=unconstrained/partial`、`physical_attainability_validated=false`；
- capacity policy 可输出 generic DAG envelope，但明确 capacity-bound；
- strict policy 缺少 QK/PV/softmax component calibration 时返回 partial；
- Phase 5 的显式审计双-WG DAG/CUPTI envelope 继续作为独立数值 gate，不能被这个自动结构 gate
  冒充为同一执行实现。

## 9. 测试设计

### 9.1 6A 核心错误合同测试

- `Diagnostic.boundary` JSON round-trip，并允许未预注册 dotted namespace；
- 改变第三方 exception message 不改变 adapter error code、boundary 或 stage status；
- 外部调用无异常返回但产物无效时稳定产生 `ARTIFACT_INVALID`；
- confirmed MemoryError/ENOSPC 与未知 worker termination 不混淆；
- device query fault injection 得到 physical partial + error，并保留 source-derived facts；
- compile fault injection 继续得到 semantic complete、compilation failed、overall partial；
- TileSight schedule fault injection 不伪造 timing；
- 未知 IR 保留 opaque node、拓扑与 coverage；
- 每个 postcondition validator 同时覆盖 valid、missing optional evidence、contradictory evidence。

### 9.2 6B CLI 纯单元测试

- `FILE:FUNCTION` 最后一个 colon 分隔和 Windows path；
- inline JSON、`@FILE`、非 object、NaN/Infinity；
- 参数互斥和 calibration `none` 映射；
- report -> human summary，不取 midpoint；
- complete/partial/failed/worker failure 的 exit code；
- stdout/stderr 分离；
- output-file atomic writer；
- worker request schema version rejection；
- worker exit/report/failure 文件组合，包括 teardown 后异常与无文件的 native crash；
- kernel 顶层 `print` 不污染 JSON stdout；
- Python、native library 向 stdout/stderr 写任意文本或非 UTF-8 bytes 都不污染 report；
- 日志超过字节上限时持续 drain、不死锁，只保存带 truncation 标记的 tail；
- CLI renderer 不修改 report。

### 9.3 CLI 单路径转发测试

用轻量 fake worker/report 验证 controller 没有分析逻辑；用真实 TileLang 环境验证 CLI 返回的是公开
Python API 的同一份 report：

```text
normalize(cli_report, remove=[timestamp, duration, temp paths])
    == normalize(to_jsonable(profile(...)), same removal)
```

归一化字段必须列举，禁止为了让测试通过递归删除所有不同字段。

### 9.4 wheel gate

隔离 venv 安装 wheel 后验证：

- `tilesight-tilelang --help` 可执行；
- console script 从安装包导入，不依赖源码 checkout；
- v2 pack 仍从 `sys.prefix/share` 发现；
- 一个不需要 TileLang 的 fake/contract CLI test 能生成合法 JSON；
- 183 安装态再执行真实 GEMM file:function。

### 9.5 stdout purity gate

测试必须按 bytes 捕获 stdout/stderr：

- JSON stdout 能被一次 `json.loads` 完整解析；
- JSON 前后没有 banner、progress、warning 或 user print；
- stderr 重定向时不输出 TTY progress；
- `--verbose` 不改变 JSON payload digest（排除 timestamp/duration 后）。

## 10. 文档交付

实现后新增：

- README quickstart：最小 GEMM 命令、参数文件、human/JSON 示例；
- migration：从实验 runner、`profile_tilelang_kernel(PrimFunc)` 迁到 file:function；
- troubleshooting：入口错误、多个 PrimFunc、TileLang/CUDA/TileSight 缺失、device mismatch、
  calibration missing、capacity-bound 与 model-best 的含义；
- CLI reference：参数、退出码、stdout/stderr 和 worker fault 行为；
- Phase 6 implementation audit：三类真实 case、183 环境、wheel 和测试数量。

## 11. 实施阶段

三个单元必须保持可分别审计；6A 完成并通过 core tests 后，6B 才能开始。6B 的 commit 不得混入 core
analyzer 修改，6C 的 specimen commit 不得反向引入 family-specific 分析逻辑。当前按用户要求先保留为
未提交 working tree 交 Claude 实现审计；审计通过后再按 6A/6B/6C/docs 逻辑边界拆分 commit。

### 6A.0 核心错误合同冻结

- 根据审阅意见冻结本文件；
- 冻结 adapter-owned error code、开放 `Diagnostic.boundary` namespace、stage propagation 和
  capability-aware postcondition 表；
- 先记录每个边界的当前行为和已知 bug，不把假设写成修复任务。

阶段 gate：合同能区分 unsupported、external failure、invalid artifact、internal invariant 和 confirmed
resource exhaustion；未知 SIGKILL 不推断为 OOM。

### 6A.1 Python API 高层错误边界审计

- 审计 entry、semantic、compile、physical、device、calibration、lowering、model 各边界；
- 保留现有具体 diagnostic code，为未知第三方异常提供 adapter-owned fallback code 与 boundary；
- 把异常文本分类降为 suggestion hint，不再用于控制流；
- 增加关键后置产物验证，修正 diagnostic severity、stage status 与 overall status 的传播不一致；
- 用 fault injection 验证可恢复错误保留可信中间产物，内部不变量错误绝不 fallback。

阶段 gate：相同边界抛出不同 message 得到相同结构化状态；device query 失败不再显示 physical complete；
compile 失败继续保持 semantic + overall partial；未知 IR 仍保留 opaque topology 和 coverage，而不是退化成
worker failure。现有 Python API 全套回归通过。6A 独立 commit。

### 6B.0 CLI 合同、Renderer 与参数解析

- 为 request protocol、failure protocol 和 CLI behavior 写 contract tests；
- 实现纯函数 JSON object loader、entry ref parser、human renderer、exit mapping；
- 用 synthetic report 覆盖 complete/partial/failed 和 fidelity 组合；
- 不先写 argparse 再反推合同，不修改分析核心。

### 6B.1 Worker 隔离

- 实现 versioned request、原子 report/private failure 文件和异常退出矩阵；
- 在 controller 侧持续 drain worker 原始 stdout/stderr，只保留有界 tail，不解析内容；
- 确保 Python API 保持 in-process；
- 不使用 `shell=True`。

阶段 gate：任意日志、非 UTF-8 bytes、大量输出和 teardown crash 均不能污染或伪造 report。

### 6B.2 Console entry point 与安装 gate

- 注册 `tilesight-tilelang`；
- 隔离 wheel/venv 测试；
- 验证 stdout purity；
- 审计 6B production diff 只包含 CLI/package-entry 文件，不含 core analyzer 改动。

阶段 gate：CLI 对同一输入转发 Python API 的同一 report；6B 独立 commit。

### 6C.0 三类 specimen 与回归

- GEMM 复用现有 import-safe factory；
- 拆出 elementwise/reduction 和 softcap Attention factory；
- 本地 ir-only 与 183 compile/device/strict/capacity 矩阵。

阶段 gate：GEMM exact 数值 gate、elementwise/reduction 与 Attention structure/fidelity gate 分别通过；
specimen 没有进入 router 或 component registry 成为特殊规则。

### 6C.1 文档与最终审计

- quickstart/migration/troubleshooting；
- 183 全量 suite 和安装态真实 CLI；
- 保留最小 JSON artifacts，不提交临时 CUDA/cubin/log；
- 形成 6A/6B/6C 三份 diff/测试/环境证据摘要；
- 再交 Claude 做实现审计后 commit/push。

## 12. 需要 Claude 重点审阅的问题

前次审阅已经接受 worker、report/failure 文件、stdout/stderr、输出格式、退出码和三类 gate 的总体合同；
本轮只需重点复审 v0.4 的边界调整：

1. 将 6A core error hardening、6B pure CLI、6C vertical regression 分成独立 gate 和 commit，是否比把
   core bugfix 混入 CLI 阶段更清晰？
2. 6B production diff 原则上只允许 `cli*.py`、console entry 和必要 package export；发现 core 问题必须
   返回 6A，是否足以防止 CLI 与 analyzer 耦合？
3. `Diagnostic.boundary` 作为公开、开放、稳定的 dotted namespace，而非 enum，兼容性合同是否充分？
4. 新增 `RESOURCE_EXHAUSTED`，但只接受明确 MemoryError/CUDA OOM/ENOSPC，不把 timeout 或未知 SIGKILL
   猜成资源耗尽，这个边界是否正确？
5. capability-aware postcondition 表是否避免了把特定 TileLang/TVM 版本字段误当稳定 ABI；还缺哪个真正
   必须冻结的后置条件？
6. 代码核对表明 compile 失败当前已经保留 semantic 并得到 overall partial，因此 6A 只加回归；这一
   校正是否同意？
7. 显式 device query 失败时保留 source-derived physical facts，将 physical 标为 partial + error，而不是
   complete 或整体 failed，是否最准确？
8. 6A 采用“先 fault injection 证明问题、再最小修复”，没有失败证据不重写现有边界，是否能控制此次
   错误系统收紧的范围和风险？
