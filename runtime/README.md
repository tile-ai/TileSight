# NCU runtime 与联合分析

报告先看 `report.html`：顶部列出预测、实测和差异，六类问题按状态排列，指标、依据与适用范围折叠展开。`analysis.json` 保存与 HTML、Perfetto 相同的诊断记录。`report` 命令同时生成 `runtime.trace.json`（真实 NCU 指标和诊断，无阶段实测时间线）。传入 `--joint` 后还生成 `joint-model/report.html` 和 `joint-model/*.trace.json`，分别展示回灌后的模型诊断与流水；NCU 诊断与模型诊断不互相覆盖。联合报告导出需要安装根报告包，但不需要 TileLang/TileSight 或 GPU。工具链接：[Perfetto](https://ui.perfetto.dev)。

`runtime/` 是独立可安装组件，H200、单个精确目标 kernel launch。采集、导入、JSON/HTML/CSV
报告依赖 Python 标准库及根包的纯合同，不导入模型或编译器；`prepare` 与 `joint` 使用根包唯一的 paired middle/device IR 准备入口。
它不实现旧 CUPTI RuntimeResult v1，NCU 时间也不是 CUPTI 统计的替代字段。

## 安装

从仓库根目录构建两个独立 wheel：

```sh
python -m pip wheel . ./runtime --no-deps -w /absolute/wheels
python -m venv /absolute/runtime-only
/absolute/runtime-only/bin/python -m pip install --no-index --find-links /absolute/wheels tilesight-tilelang-runtime==0.4.0
```

Windows 对应可执行文件在 `Scripts/`。runtime 精确依赖根 wheel 0.4.0，根包不依赖 runtime。联合环境
另提供可用 TileLang 及干净官方 TileSight checkout（revision
`7dd2179f0e8f89039cd1296b184750cde759fa5d`），继续使用 DAG/model_native，不迁移 Program/analyze。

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
表格内截断/多列/无效身份记录与未闭合引号是结构错误，不丢弃残行；只允许空行或
单字段`==PROF==`尾部边界，尾部后禁止表格数据，不按日志正文推断状态。原CSV不改写。
可选`metric_keys`是集中注册表中的唯一key清单；未请求的指标保存missing/not-requested，
架构未提供的仍是unsupported。LaunchStats可能额外返回软件指标，是否supported只看真实raw值。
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
  "target": {"kind": "cuda", "arch": "sm_90a"},
  "tilesight_source_root": "/absolute/TileSight"
}
```

```sh
tilesight-tilelang-runtime prepare --entry entry.json --output manifest.json
tilesight-tilelang-runtime capture --request request.json --manifest manifest.json --output capture-002 --ncu /absolute/ncu
tilesight-tilelang-runtime joint --entry entry.json --observation capture-002/observation.json --output joint.json
tilesight-tilelang-runtime report --observation capture-002/observation.json --joint joint.json --output joint-report
```

prepare 运行一次纯 IR lowering，同时取得 pre-LowerTileOp 逻辑与最终 host/device 执行环境，输出 tile 操作、Phase、依赖、buffer 索引；
不查询 GPU、不生成 CUDA/PTX、不调用成本模型。joint 生成一次准备对象并复用于 manifest、baseline 和观测重算，再运行相同正式 TileSight
Work/访存需求→Timing→DAG/native 调度，保留 baseline 与 joint 两套结果。

联合 capture 需要 driver receipt：request 的 `driver_receipt_path` 指向 driver 产生的 JSON，
新 receipt v4 包含 driver 独立取得的 `source_manifest`、其完整 `manifest_digest`、`manifest_identity_digest`、`source_identity`、实际 compiler 构建与有效编译配置、GPU UUID/name/SM数、warmup、target_calls=1。不能把请求摘要复制到 driver 收据来代替实际解析。
附带的 `tools/run_ncu_source_case.py` 复用源入口并编译一个静态 PrimFunc，可作为示例 driver；
请求 command 使用该脚本的 `--entry`、`--receipt`、`--warmup`，并用 profile_from_start=off。
它分配全部显式 buffer（默认零，可应用 uniform_tensor 输入），不做数值正确性验证；
含动态 scalar 参数或特殊 JIT 编译配置的 case 使用保留原配置的已有 driver。不能把任意
外部命令仅靠声明的源码与模型关联。

跨进程 manifest 的 stable_source/context 摘要涵盖源码、入口选择、factory/specialization、
规范化 IR、有效参数/输入/形状；完整 bundle/context 摘要用于本次联合执行内。
prepare 默认生成 manifest v4：中央 AnalysisRequest 保存构造请求，PreparedAnalysis 拥有同次 capture 与完整逻辑结果，纯 codec 只投影、编解码和核对身份，不重新建树。有效输入以 parameter/shape identity、ABI dtype 和值为准；别名、声明渠道及编译配置来源只作为完整产物证据。精确 target/host/pass/flags/compiler、五份完整 IR 摘要、device kernel 和各字段事实/回退来源均纳入 workload 身份。原 TVM structural hash 放在 `process_evidence`，`source_index` 仅展示。IR 摘要变化时明确拒绝复用，不删除 layout 或近似匹配；持久 capture 缓存禁用。JSON driver/joint 路径拒绝 live `runtime_arguments`，应提供可核验的 JSON 输入值和形状。

联合报告的 Phase 索引来自当前 joint 进程，捕获索引另存，不把不同进程的 ID 混接。旧 manifest/receipt v1/v2/v3 仍可读取报告，但不能生产新 receipt 或授权新的观测回灌/joint；本轮不提供补摘要迁移器。历史身份说明见[身份修正说明](../docs/design/runtime-source-identity-v2-20260914-cn.md)。

## 反馈与报告边界

|类别|处理|
|---|---|
|A 执行条件|匹配 grid/block/cluster/H200/SM 数及成本上下文后，采用 NCU 理论各资源 CTA/SM 上限。源估计、观测物理容量及官方实际提交/支持数分别保留；achieved occupancy 不作容量|
|B 访存候选|优先采用同口径全路径 L2/DRAM 分方向流量，按原访问需求与完整 kernel 发生次数分配，保存总量/权重/采用值/Phase集合；本次 native 实际消费对象与digest同源|
|B 命中计数|缺直接L2/read总量时，LSU global-read L1 hit+total sector计数派生miss×32字节，反馈至完整普通LSU读集合的官方L2请求需求；保留原计数、分母、路径证明及按源需求权重分配的采用值|
|B 其他计数|LD/ST请求、L2 hit/miss、TMA指标照实报告；无等价需求单位/路径证明不采用。不会用 LSU L1/TEX 替换官方 L1.5 或 TMA；L2 miss不能直接当作全部DRAM流量|
|C 诊断|duration、利用率/IPC/occupancy、stall/barrier、bank/wavefront、local/spill、atomic、动态指令/分支/谓词、频率只报告，不重定标官方能力|

NCU 无法排除 local/spill/atomic 时，全路径访存反馈不采用。没有完整访问 owner、方向混合、
零权重、异质成本 context、cache request_count 未包含 finite_region/persistent/actor 次数时，
保留源估计并报告原因。直接层级 bytes 和 hit/miss 推导流量不会双重采用。32B sector转换
保留原始sector数，request不是bytes。跨层级分配不是整个Phase时间缩放。
普通 periodic 次数须由缓存绑定的内外循环位置和源 multiplicity ledger 共同证明：
循环内完整次数为 CTA 数乘轮数，循环外保持 CTA 数，已计入 Work 的轴不重复相乘。
证据记录原缓存请求数与完整次数，二者不能混用。详见[发生次数绑定](../docs/design/runtime-occurrence-binding-20260914-cn.md)。
派生路径要求所有可能贡献LSU read计数的源global read唯一纳入：明确LDST、直接读语义、
exact global→private register copy可证明；只排除显式TMA。未知读、隐式global→shared、
cp_async未证明口径或LSU/TMA合并记录使整个派生候选不采用，不能只按默认coalesced标签猜。
根ObservedModelInputs v1增加默认空的cache_counts可选字段；旧构造兼容，根包仍不导入runtime。

六问题视图按集中规则输出数值判断：高利用/高stall、低cache复用、sector/request、额外local/
bank计数、SM离散和occupancy差距；有joint时对精确同access/发生次数集合比较纯模型原访存估计。
每条规则给实际数值、分母、阈值、来源、scope；默认阈值是工具筛查启发式，不是NVIDIA标准。
低于阈值仅表示该规则未触发，缺证据不标green。高利用或低命中仅给线索，不确定因果。
NCU 汇总不能证明真实 Phase 起止、重叠或某 CTA 的实测代价；overlap仍明确证据不足。

独立报告可用`report --thresholds thresholds.json`覆盖集中阈值，例如
`{"utilization_pct": 85, "low_cache_hit_pct": 15}`。完整默认表见
[补充设计](../docs/design/ncu-runtime-amendment-20260914-cn.md)，HTML详情可折叠，CSV保留规则对象。

无模型时模型差异not_compared。同源同kernel_body范围时，即使环境未知/不匹配，也并列原模型、
联合、NCU秒数和`(model-observed)/observed`有符号差异；这不是精度达标声明。异源/异scope、
零或缺失duration拒绝差值计算。旧v2 duration_s按注册语义解释为单kernel GPU body，显式scope优先。
`joint --comparison-reference reference.json`可提供带`source`出处的参考采集条件：
`source_identity`（manifest中的同源身份）、`device_name`、`sm_count`、`sm_frequency_hz`、完整
`capture`配置。逐字段结果为matched/mismatched/unknown；缺参考为unknown。可选
`frequency_tolerance_pct`默认1%；`relative_difference_tolerance`仅在环境matched时用于明确阈值评估，
默认not_assessed。参考出处由提供者负责，不将同次观测的回显当成官方定标准确性证明。
官方max_freq只是配置，不是准确实测定标频率。实际频率、利用率和duration绝不改变官方成本。

JSON 是共用报告对象，HTML/CSV 不调用模型；CSV含指标、六问题、源tile索引及联合分配表。
本轮不修改另一分支的 Perfetto；将来可由该 JSON 接口消费，不伪造时间戳。

验证结果及尚未完成的现场范围见 [验证记录](../docs/validation/ncu-runtime-joint-20260914-cn.md)。
本轮四项修订与新增现场证据见[补充验证](../docs/validation/ncu-runtime-amendment-20260914-cn.md)，
不能用旧版六个表头或前次PASS替代本轮数值诊断及命中反馈验收。
