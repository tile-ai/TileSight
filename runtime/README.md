# NCU runtime 与联合分析

`runtime/` 是独立可安装组件，H200、单个精确目标 kernel launch。采集、导入、JSON/HTML/CSV
报告仅依赖 Python 标准库；`prepare` 与 `joint` 可选使用根包的 Python/get_tir 语义入口。
它不实现旧 CUPTI RuntimeResult v1，NCU 时间也不是 CUPTI 统计的替代字段。

## 安装

从仓库根目录构建两个独立 wheel：

```sh
python -m pip wheel . ./runtime --no-deps -w /absolute/wheels
python -m venv /absolute/runtime-only
/absolute/runtime-only/bin/python -m pip install /absolute/wheels/tilesight_tilelang_runtime-0.3.0-py3-none-any.whl
```

Windows 对应可执行文件在 `Scripts/`。可选联合环境同时安装根 wheel 和 runtime wheel，
另提供可用 TileLang 及干净官方 TileSight checkout（revision
`48e4158459bee5df830ae4ab7dda541edaa3dc4d`）。根包不依赖 runtime。

## 独立采集和离线报告

请求文件示例（命令必须运行用户自己的精确目标 driver）：

```json
{
  "schema_version": "tilesight-ncu-request/v2",
  "target": {"symbol": "main_kernel", "name_base": "function", "launch_skip": 0},
  "device": {"uuid": "GPU-REPLACE-WITH-ACTUAL-UUID"},
  "capture": {
    "cache_control": "none", "clock_control": "none",
    "replay_mode": "application", "warmup": 5, "profile_from_start": "off"
  },
  "command": ["/absolute/python", "/absolute/driver.py"]
}
```

```sh
tilesight-tilelang-runtime capture --request request.json --output capture-001 --ncu /absolute/ncu
tilesight-tilelang-runtime report --observation capture-001/observation.json --output report-001
tilesight-tilelang-runtime import --csv existing.csv --request request.json --output observation.json
```

NCU query-metrics、版本、实际 argv、stdout/stderr、CSV、`.ncu-rep` 及摘要保存在新输出目录。
只按退出码、artifact 和结构化 CSV 判断执行结果。进程/权限/解析失败写 failed；缺失、
不支持或单位不符写 partial，绝不填零。输出目录/CLI输出文件已存在会拒绝覆盖。
标准 raw CSV 支持长表及宽表（必须保留单位行）；多 launch、重复冲突值、symbol 不符拒绝。
已有 `.ncu-rep` 可先通过官方命令导出：

```sh
ncu --import capture.ncu-rep --page raw --csv --print-units base --kernel-name-base function
```

保存该命令 stdout 为 CSV；需保留原版本、cache/clock/replay 与身份来源。`import --provenance`
接受 provenance JSON 或已有 observation（复用其 provenance）。未知历史身份只能独立报告，
不能凭名字联合。运行配置不能靠自然语言日志猜测；不运行 sudo、不修改权限/驱动/锁频。

`profile_from_start=off` 要求 driver 在预热后调用 cudaProfilerStart/Stop；`warmup` 是 driver
协议声明，NCU 本身不执行预热。默认选择一个匹配 symbol 的 launch，并精确保存其 ID、
context、stream、device。application replay 保持原预热/cache 条件，但应用须确定性重放。

## 源准备与联合重算

entry.json 是现有 `profile_source_file` 的关键字参数对象，例如：

```json
{
  "file": "/absolute/repo/examples/kernels/gelu.py",
  "function": "build_kernel",
  "factory_args": {"N_total": 67108864, "threads": 128, "num_per_thread": 16, "dtype": "bfloat16"},
  "tilesight_source_root": "/absolute/TileSight"
}
```

```sh
tilesight-tilelang-runtime prepare --entry entry.json --output manifest.json
tilesight-tilelang-runtime capture --request request.json --manifest manifest.json --output capture-002 --ncu /absolute/ncu
tilesight-tilelang-runtime joint --entry entry.json --observation capture-002/observation.json --output joint.json
tilesight-tilelang-runtime report --observation capture-002/observation.json --joint joint.json --output joint-report
```

prepare 只运行源 frontend/normalization/values，输出 tile 操作、Phase、依赖、buffer 索引；
不查询 GPU、不调用成本模型。joint 重新生成原始纯模型结果，再运行相同正式 TileSight
Work/访存需求→Timing→DAG/native 调度，保留 baseline 与 joint 两套结果。

联合 capture 需要 driver receipt：request 的 `driver_receipt_path` 指向 driver 产生的 JSON，
包含 `manifest_digest`、`source_identity`、GPU UUID/name/SM数、warmup、target_calls=1。
附带的 `tools/run_ncu_source_case.py` 复用源入口并编译一个静态 PrimFunc，可作为示例 driver；
请求 command 使用该脚本的 `--entry`、`--receipt`、`--warmup`，并用 profile_from_start=off。
它分配全部显式 buffer（默认零，可应用 uniform_tensor 输入），不做数值正确性验证；
含动态 scalar 参数或特殊 JIT 编译配置的 case 使用保留原配置的已有 driver。不能把任意
外部命令仅靠声明的源码与模型关联。

跨进程 manifest 的 stable_source/context 摘要涵盖源码、入口选择、factory/specialization、
PrimFunc、规范 IR、有效参数/输入/形状；完整 bundle/context 摘要用于本次联合执行内。
两者分开，因为基线部分 semantic stable_id 在独立进程间并不稳定。展示索引不参与身份
匹配，但 capture receipt 的摘要仍覆盖原始完整 manifest。

## 反馈与报告边界

|类别|处理|
|---|---|
|A 执行条件|匹配 grid/block/cluster/H200/SM 数及成本上下文后，采用 NCU 理论各资源 CTA/SM 上限。源估计、观测物理容量及官方实际提交/支持数分别保留；achieved occupancy 不作容量|
|B 访存候选|优先采用同口径全路径 L2/DRAM 分方向流量，按原访问需求与完整 kernel 发生次数分配，保存总量/权重/采用值/Phase集合；本次 native 实际消费对象与digest同源|
|B 其他计数|LD/ST requests/sectors、cache hit/miss与分母、TMA指标照实报告；无等价需求单位/路径证明不采用。不会用 LSU L1/TEX 替换官方 L1.5 或 TMA|
|C 诊断|duration、利用率/IPC/occupancy、stall/barrier、bank/wavefront、local/spill、atomic、动态指令/分支/谓词、频率只报告，不重定标官方能力|

NCU 无法排除 local/spill/atomic 时，全路径访存反馈不采用。没有完整访问 owner、方向混合、
零权重、异质成本 context、cache request_count 未包含 finite_region/persistent/actor 次数时，
保留源估计并报告原因。直接层级 bytes 和 hit/miss 推导流量不会双重采用。32B sector转换
保留原始sector数，request不是bytes。跨层级分配不是整个Phase时间缩放。

六问题视图覆盖 pipeline 瓶颈、跨层搬运、cache、重叠不足、负载不均、模型偏差；全部给出
scope/可用和缺失证据。NCU 汇总不能证明真实 Phase 起止、重叠或某 CTA 的实测代价，
这些项目明确 insufficient_evidence。无模型时 not_compared；同源联合时并列三套时间，
若官方成本基准缺乏同采集条件参考或频率不匹配，不给相对误差结论。频率绝不改变成本。

JSON 是共用报告对象，HTML/CSV 不调用模型；CSV含指标、六问题、源tile索引及联合分配表。
本轮不修改另一分支的 Perfetto；将来可由该 JSON 接口消费，不伪造时间戳。

验证结果及尚未完成的现场范围见 [验证记录](../docs/validation/ncu-runtime-joint-20260914-cn.md)。
