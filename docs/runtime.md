# Runtime 组件与兼容接口

NCU 单 kernel 采集、独立报告及官方模型联合输入位于根目录独立包
[runtime/](../runtime/README.md)，使用 observation v2 和单独 CLI。该实现不把 NCU
字段写进旧 CUPTI v1 complete。以下文档保留旧 CUPTI 预留接口的兼容说明。

旧 CUPTI v1 执行器尚未实现。其 `NotImplementedRuntime` 不编译、不启动
kernel、不查询 GPU、不运行进程，也不调用模型；它只返回 `not_run` 和原因
`runtime_not_implemented`。已有 CUPTI/NCU 实验工具仍是独立工具，不能据此宣称
runtime 产品已完成。

本阶段提供可跨进程传递的请求/结果合同，以及已有实测数据的报告适配。
所有时间单位均为秒。输入只能包含 JSON 数据和 artifact 引用，不能携带现场
PrimFunc、tensor、schedule、设备对象或函数。

## 发起一个尚未执行的请求

使用已有的、经过封口校验的 stable workload identity v2 或 v3。不要仅凭 kernel
名称关联模型和实测；新建身份仍调用 `contracts.identity.workload` 中的唯一实现。

```python
import json
from pathlib import Path
from tilesight_for_tilelang.contracts.runtime import RuntimeRequest
from tilesight_for_tilelang.runtime import NotImplementedRuntime
from tilesight_for_tilelang.report import render_report_html

identity = json.loads(Path("stable-workload.json").read_text(encoding="utf-8"))
request = RuntimeRequest(
    request_id="runtime.request.001",
    identity=identity,
    case_id=identity["test_id"],
    capture_id="capture.001",
    input_artifacts=("inputs.json",),
    device=dict(identity["gpu_target"]),
    timing_scope="kernel_body",
    warmup=10,
    repeats=100,
    capture_config={"method": "cupti_activity"},
)
result = NotImplementedRuntime().run(request)
result.require_request(request)
assert result.status == "not_run"
assert result.statistics is None
render_report_html(result.payload(), "runtime-not-run.html")
```

这里的 `stable-workload.json` 应来自真实案例的身份记录。代码只创建请求和报告，
不会读取 `inputs.json`、启动采集或生成实测样本。artifact 引用可以是路径或 URI
字符串；合同只保存它们，不替调用方检查文件存在性或获取文件。

`RuntimeRequest.payload()` 与 `RuntimeRequest.from_payload()` 提供普通 JSON
往返；schema 为 `tilesight-for-tilelang-runtime-request/v1`。请求摘要覆盖完整请求，
包括 case/capture ID、输入引用、设备、计时范围、warmup/repeats 和 capture config。
设备必须与稳定身份中的 architecture/device_class 一致，可额外指定 `uuid`。
`warmup` 为非负整数，`repeats` 为正整数。`wall_time` 可以表达未来请求，但目前
没有对应执行能力；占位实现仍只返回 `not_run`。

## 结果与已有 CUPTI 证据

`RuntimeResult` 的 schema 为 `tilesight-for-tilelang-runtime-result/v1`，同样提供
`payload()` / `from_payload()`。结果保存 request ID/digest、稳定身份、case/capture ID、
计时范围、环境、测量/统计方法、session ID、artifact 引用、相关性证据和原因。

| 状态 | 含义与数据 |
| --- | --- |
| `not_run` | 未执行；无 statistics、session 或测量方法，必须说明原因 |
| `complete` | 有完整的已有 CUPTI 样本及身份/环境证据；不是报告层执行了采集 |
| `failed` | 执行/捕获失败；保留原因和可用日志引用，不携带完成测量 statistics |
| `unsupported` | 请求不受实现支持；保留原因，不携带完成测量 statistics |

完整结果直接使用 `contracts.runtime.cupti.CuptiKernelStatistics` 的原 11 个字段。
`durations_s` 是原始 trace 样本；mean、median、分位数、极值和标准差都来自原统计
记录。本接口不重新计算或四舍五入统计，不从 summary 重建样本。它检查有限正数、
样本数与实例数、launch signature 等结构，但不能代替采集工具对原始文件的审计。

当前完整结果只接受 `measurement_method="cupti_activity"`、
`timing_scope="kernel_body"`；不能把 CUPTI kernel 时间改标为含 launch 的 wall time。
完整结果还必须提供：

- 非空 `statistics_method`、真实 `session_id` 和原始 artifact 引用；
- `environment.device` 中的 architecture/device_class/uuid，非空 software 映射，
  以及 clocks 记录；时钟未取得时明确写 `null`，不要填造一个频率；
- `correlation_evidence.measurement_identity` 中已有的 sealed measurement-evidence
  v1 身份。它复用现有校验，并核对 workload digest、精确 CUDA symbol、launch
  signature 和观察到的设备 UUID。

`result.require_request(request)` 核对完整请求关联、计时范围和稳定身份；对于完整
结果还核对 requested repeats 与 sample count，以及请求中明确指定的设备 UUID。
结果文件本身的封口摘要不是外部真实性证明；未来采集方仍须独立观察并保存真实
执行身份、配置和原始文件，不能把请求字段的回显当作实测证明。

## 报告与后续接入

`report.adapters.runtime.build_runtime_report_view` 产生现有共享的
`ReportViewModel`，包含 summary、runtime_statistics、runtime_samples、runtime_evidence
四张表。公共 `report.render_report_html` / `render_report_tables` 可直接消费结果
payload，沿用现有转义、CSV 单元格处理和原子发布。

`not_run` 的统计表和样本表只有表头，没有零耗时行。完整结果按原样展示所有统计
字段和每个 duration；没有真实起点的 duration 样本不会被编造成 launch 或 phase
时间线，因此该 adapter 的 timeline 为空。runtime HTML 使用“实测证据”措辞，
不套用“完整 kernel 模型时间”的标题。

本适配器不计算模型误差、不生成折算 phase 时间、不加入校准能力。已有比较逻辑
仍以 `report.comparison` 为唯一实现；需要比较时必须先满足其身份、计时口径和
证据前提，不能把 `not_run` 或零值当作测量分母。原来五种 source 报告输出保持不变。

未来同事只需实现 `runtime.protocol.Runtime.run(request) -> RuntimeResult`，并通过
明确的外部配置注入调用方。当前没有插件自动发现、设备探测或隐式启动接口。
