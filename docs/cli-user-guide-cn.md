# Python 与命令行用户指南

当前主要入口是 `tilesight-tilelang-source` 与 `model.api.profile_source_file`。它们从可信Python构造函数取得TIR，产生source-profile/v1数据；不会自动运行CUPTI或NCU。

2026-09-22 集成版新增 **Python 接口**的 `analysis_path="middle-ir" | "high-ir" | "auto"`，尚未新增对应 CLI 参数。不传时保持旧 middle 请求与 manifest 行为。显式路径使用新版请求，当前旧 v4 manifest 会拒绝，不可直接用于新的 runtime/joint 准备；high 结果标为源层估计且不具备联合反馈资格。auto 只对已登记原因回退，不代表所有 middle 失败都能恢复。详细边界见[首页分析路径](../README.md#分析路径)。

## 命令行

```bash
tilesight-tilelang-source FILE:FUNCTION --target sm_90a --output report.json
tilesight-tilelang-source --help
```

`FILE` 是Python文件，`FUNCTION` 是构造函数名，不是PrimFunc名。路径按最后一个冒号分开，所以可以使用Windows驱动器路径。构造函数必须符合当前入口支持的返回形式，并能解析出唯一选中的PrimFunc；多个候选时不要靠显示名称猜测。

| 参数 | 含义 |
|---|---|
| `--factory-args JSON或@FILE` | 构造函数参数，默认空对象 |
| `--specialization JSON或@FILE` | 调度/特化参数，默认空对象 |
| `--input-values JSON或@FILE` | 影响工作量或控制数量的显式输入值证据，默认空对象 |
| `--prim-func NAME` | 需要明确选中时指定PrimFunc |
| `--target sm_90a` | 必需；明确 CUDA 架构，不通过 GPU 自动推断 |
| `--target-host`、`--pass-configs JSON或@FILE`、`--compile-flag` | 编译配置；重复 `--compile-flag` 保留顺序，与 builder/PrimFunc 配置冲突时拒绝 |
| `--kernel-id ID` | 报告中的kernel标识；不是更改模型规则的开关 |
| `--tilesight-source-root PATH` | 固定TileSight checkout绝对路径；否则读取 `TILESIGHT_SOURCE_ROOT` |
| `--output FILE` | 必需；结果JSON路径 |
| `--report-html FILE` | 可选；同时生成HTML |
| `--report-tables DIRECTORY` | 可选；同时生成CSV和摘要索引 |
| `--report-dir DIRECTORY` | 推荐；生成 HTML 问题总览、Perfetto 流水、诊断 JSON 和 CSV |
| `--diagnostic-thresholds JSON或@FILE` | 可选；覆盖版本化的模型诊断筛查阈值，默认空对象 |
| `--overwrite-report` | 明确允许替换已有 HTML/CSV/报告包目标 |

JSON参数必须是对象，不接受NaN/Infinity。建议用引号包住 `"@inputs.json"` 以兼容不同shell。所有输出目标必须彼此不同且不相互嵌套。`--overwrite-report` 控制 HTML/CSV/报告包，JSON `--output` 沿用原有原子写入行为，可能替换同名文件；请选择合适的新路径。

结果文件是数据通道。不要解析TileLang、TVM或TileSight的普通终端日志取得模型结果。

| 退出码 | 含义 |
|---|---|
| `0` | 模型结果状态为complete |
| `3` | 得到结果，但状态不是complete |
| `2` | 参数/分析失败或报告发布失败 |

解析器在启动分析前拒绝参数时不保证写结果文件。分析失败会写 `status="failed"` 的JSON；若只是报告发布失败，已成功写出的模型JSON不会被失败对象覆盖。

## Python

```python
from tilesight_for_tilelang.model.api import profile_source_file

result = profile_source_file(
    "kernel.py",
    function="build_kernel",
    factory_args={"n": 8192},
    target={"kind": "cuda", "arch": "sm_90a"},
    specialization={},
    input_values={},
    tilesight_source_root="/absolute/path/to/TileSight",
)
payload = result.payload()
digest = result.digest()
```

`kernel.py` 是你的可信kernel构造文件，此例不是仓库现成fixture。`profile_source_file` 还接受 `prim_func_name`、`kernel_id`、`source_root`。`source_root` 用于Python入口的导入范围，不是TileSight路径；CLI没有同名参数。

已有PrimFunc时使用：

```python
from tilesight_for_tilelang.model.api import profile_source_primfunc

result = profile_source_primfunc(
    prim_func,
    kernel_id="example",
    model_parameters={"n": 8192},
    target={"kind": "cuda", "arch": "sm_90a"},
    specialization={},
    input_values={},
)
```

该函数另外接受 `source_ref`、`tilesight_source_root`、`runtime_arguments`。后者是模型读取必要输入证据的参数，不会启动runtime执行器。现场 `SourceTileSightProfile` 属于model；跨进程或交给新report包时传 `payload()`。字段权威位置见[数据格式](data-contracts.md)。

## 状态与排错

默认 middle 入口调用 `lower_to_host_device_ir`，在 `LowerTileOp` 前保留逻辑树，并尝试关联同次最终 host/device kernel。可靠执行字段优先用 device 事实；暂缺证据可回退本次中间层估计，报告保存来源与原因。取得有效 middle 后，可选后续 lowering 或 device 归属失败不应否定它；单 middle 对应的 device 函数无法唯一确认时，保留模型结果，但不授予依赖该关联的 runtime 资格。中间层本身无法取得、输入/配置或完整性冲突、分析对象确实含不支持的多个 launch 时仍按相应错误处理。high 入口不执行这条 lowering 流程；auto 是否尝试 high 由登记原因决定，不能把任何编译错误自动当成可回退。

文件入口会执行用户模块 import、factory 和 get_tir；它们必须只构造 IR，不能自行调用 JIT 编译或查询/执行 GPU。公共分析流水线本身不调用 codegen，但不是任意 Python 的隔离沙箱；隐藏 GPU 也不阻止 factory 进行离线 NVCC 编译。已知提前编译或 import 查询硬件的入口不属于本轮支持范围，须先修正入口，不能靠模型 fallback 掩盖。全仓发现的具体边界见[验证记录](validation/device-execution-context-validation-20260921-cn.md)。

`prepare_source_file` / `prepare_source_primfunc` 可在不计算成本时取得准备对象，交给 `profile_prepared_source`。旧请求的 runtime manifest 继续复用符合资格的准备对象；显式新路径请求暂不能导出 v4 manifest，auto 候选也不是最终 manifest。序列化执行上下文不自带可信开关：device 执行上下文仍需当前进程核验；high 使用独立来源证明，不能伪装成已核验的 device 上下文。不启用持久 capture 缓存。Python 工厂构造参数保留在身份中，不作为同名内部循环轴赋值。

本分支固定 TileSight preview `7dd2179f0e8f89039cd1296b184750cde759fa5d`，仍用既有 DAG / `model_native` 接口，尚未迁移 `Program/analyze`。

source生产端状态为 `complete`、`semantic_incomplete` 或 `projection_unsupported`。CLI还可能产生failed对象。complete仅说明本次请求的既有模型路径完成，不是测量准确率承诺。

依赖缺失时先检查TileLang/TVM环境和固定TileSight路径；缺输入时读取结构化错误并补 `input_values`；图或成本投影不支持时保留原始结果和输入来源，不用零替代缺失时间。报告文件冲突时指定新路径或显式覆盖，不重复分析来掩盖发布错误。

旧 `tilesight-tilelang` 命令与 `profile` / `profile_primfunc` / `profile_tilelang_kernel` 编译 API 已删除。文件分析改用本页的 `tilesight-tilelang-source` 或 `profile_source_file`；已有 PrimFunc 改用 `profile_source_primfunc`。这是显式入口迁移，不是同名函数自动改变分析语义。已有报告 JSON 仍可由报告入口读取，不需要恢复旧成本执行器。
