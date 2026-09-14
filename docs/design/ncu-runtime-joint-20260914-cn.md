# NCU runtime 与官方模型联合输入设计

基线：474b45b1c8c027c8d722ebcc00cb7722a6d95fed。独立 worktree / 分支：
`tilesight-for-tilelang-runtime-20260914` / `feat/ncu-runtime-joint-20260914`。
主工作树的 shuffle/dependency 未提交工作与 Perfetto 分支均不修改、不合并。
已检查工作区及祖先 AGENTS.md（无适用文件）。

## 1. 产品边界和安装冻结

根目录 `runtime/pyproject.toml` 独立 setuptools wheel，distribution
`tilesight-tilelang-runtime`，包 `runtime/src/tilesight_tilelang_runtime`，CLI
`tilesight-tilelang-runtime`。Python >=3.10；采集、归一化、独立报告仅标准库，
无需根包或官方 TileSight。可选 `joint` extra 依赖同版本根 distribution。
根包新增正式模型观测输入合同，不导入 runtime。依赖方向 runtime joint → 根模型。
根 source CLI 和 CUPTI RuntimeRequest/Result v1 保持原合同；新 NCU 采用
`tilesight-ncu-observation/v2` 和 `tilesight-runtime-report/v2`，不是 v1 complete。

H200、单次目标 kernel launch；复用 Python/get_tir IR 的操作和 pipeline 索引。
不恢复 SASS 图、动态 IR workload 或操作组实测耗时，不分类 kernel family。
协议已实际读取 docx 1.1/1.2/1.3。汇总 NCU 无法证明真实 Phase 时间线和重叠，
报告必须列证据不足，不能宣称已满足协议所有运行期 tile 实测代价要求。

## 2. 职责和唯一合同

`metrics.py` 集中 MetricSpec（NCU 原名、canonical key、单位、层级、方向、路径、
反馈分类、分母/计数语义）。`contracts.py` 验证请求、设备、launch、采集环境、
源身份、每项 supported/missing/invalid、原始 artifact 摘要。缺失不等于零。
`collect.py` 查询实际 ncu version/metrics，使用结构化退出码和 CSV；捕获 stdout/stderr
作 artifact 但不靠自然语言判断成功；精确 symbol + launch-skip/count=1，过滤准备 kernel。
显式 cache/clock/replay control、warmup 和目标命令；保存 GPU UUID、SM 数、版本、
原始命令、报告/CSV hash。权限失败停止；不改驱动、权限、锁频。
`importer.py` 支持官方 raw CSV 的长表和宽表（含单位行），拒绝多 launch 混合。
原 report 用 `ncu --import --page raw --csv --print-units base` 转换。
`associate.py` 只做同源身份/launch/硬件/范围匹配及选择，不计算成本。
`joint.py` 读取同一次正式 source profile 的 SourceDAG，保存 baseline，附显式模型输入，
重新运行原 schedule_source_dag + model_source_native_latency；不改原结果。
CLI 的 SourceDAG 来自根 `profile_source_file` 重新执行原 file/function/factory_args/
specialization/input_values 入口；绝不把 profile JSON 中的 assessment 当作可解码 DAG。
prepare 命令先保存入口、bundle/quantity context 摘要和预期 launch；capture request
携带该 manifest，joint 重新提取并验证摘要。重算复用有效 parameter_bindings、buffer
shape bindings、quantity_context 和 execution_region_plan。源输入变化必须重新 prepare。
`report.py` 一个结果对象同时导出 JSON/HTML/CSV，未来 Perfetto 可消费该对象。

## 3. 集中反馈分类

|类别|观测|选择及消费|
|---|---|---|
|A|grid/block/cluster、register allocation、static/dynamic/allocated SMEM、理论 occupancy 各资源 CTA/SM limit|先精确校验源 launch 与设备；变化涉及 workload 的 grid/block 不静默替换，需重新提取对应配置；本轮匹配配置采用实际资源上限。cluster 非1在当前官方 adapter 不支持时明确未采用。物理理论容量和官方实际提交/支持分别记录；不把 achieved 当容量|
|B|global LD/ST requests/sectors/bytes，L1/TEX 和 L2 计数及 rate，L2/DRAM 分方向流量，可区分 TMA|按同层级、方向、路径集合找到模型原访问需求；核验完整所有权与执行倍数，再按原需求比例分配；记录原估计/观测总量/每项权重/采用值/出处/受影响 Phase。无权重、路径或口径不匹配只报告|
|C|duration、achieved occupancy/warps、TC/CUDA/SFU/IPC/带宽、stall/barrier、bank/额外 wavefront、spill/local、atomic、动态计算/谓词/分支、频率|只报告，不回灌。不按实测 duration 缩放 Phase，不用同 case utilization 或频率缩放官方能力。spill 超出模型解析范围|

请求、sector、bytes 保留不同单位；仅已定义 32B sector 才转换流量，原值仍保留。
rate 必须保存对应计数分母且按计数加权；只有 rate 没计数时不回灌。
实际层级 bytes 与 hit/miss 推导同一流量互斥，同一资源方向路径只一个 owner。
L1/TEX 普通 LD/ST 不映射到官方 L1.5 容量/语义不等价项，更不能覆盖 TMA。
本轮优先采用可验证直接 L2/DRAM 流量，无法证明 rate 映射的候选完整报告原因。

## 4. 正式模型接口

根包 `contracts/model_observation.py` 定义冻结 ObservedModelInputs、执行条件和
访存集合输入；SourceDAG 新增可选 `observed_inputs`（与 bundle.semantic 分离，
默认 None 保持所有纯模型路径）。绑定者核验 bundle/context digest，禁止复用错源输入。
访存绑定器在官方 make_op_group 前用输入重建各层需求；不覆盖计算资源、不修改 Phase
总时间。原 cache evidence 标明 source estimate，选用流量有独立 evidence。
同一观测在不同 cost context 不能重复消费；只有可证明完整 occurrence 数与上下文
同质的集合才分配；复杂不一致上下文保留源估计，联合报告 partial。
source_launch_residency 接受实际资源 CTA/SM 上限，所有原使用该入口的正式 native
路径自然重算 grid；原固定1的 persistent 专项路径必须显式报告未采用而非隐藏忽略。
baseline/joint 同官方 revision、GPU、model params、source bundle 和输入值。

## 5. 六问题报告

pipeline 瓶颈：kernel 资源利用/调度 stall 仅给提示，关联源 Phase 集合不是实测 Phase。
跨层搬运：按层/方向展示一次汇总计数，分配表不再次求和计为 kernel 总量。
cache：展示分母及各路径 hit/miss，预测对照仅同口径；缺失显示未比较。
compute/IO 重叠：汇总无法确定实际重叠，明确 insufficient_evidence。
负载不均：SM/SMSP max/min/avg 可提示离散，平均 occupancy 不能定位某 CTA。
模型偏差：baseline/joint latency 与 NCU kernel duration 并列；环境不一致时未比较；
无模型时 not_compared，不显示绿色成功。

## 6. 阶段和验证 gate

1. 独立设计 reviewer 审阅本文件，处理阻塞项后实施。
2. 实现合同/采集/导入/报告，再接正式成本与 native 入口。集中测试：单 kernel 选择、
单位与 missing、配额总量守恒、单 owner、错源/上下文拒绝、TMA 隔离、纯模型不退化。
3. 根包和 runtime wheel 构建并隔离环境安装，从 repo 外运行 CLI；重用现有模型测试。
独立 runtime-only venv 跑 import/report，另一个 joint venv 安装两 wheel，防止隐式依赖。
4. 小规模 H200 现场：183 已查 SSH alias tileops-dev，GPU0 SM1500/mem3201，
RmProfilingAdminOnly=0；101 ncu2025.1.1/2025.3.0 可用。新建专属临时目录，
复用既有 bridge/driver 精确目标；GEMM/GQA/sum/GELU 输入>=8k，至少一个代表 case
完成真实导入+正式联合重算，其余逐项记录。历史真实 sum CSV 可作离线导入 gate，
但历史源身份与新 case 不一致则不得联合。
联合现场 gate 至少一项 A 或 B 输入确实被正式 binder 采用，并保留采用前后需求、官方
Timing 或 grid 提交证据；全部 report-only 不算联合 gate 通过。II 仅在模型存在合法
periodic 结构时输出；非 periodic case 明确 not_applicable。
5. 独立实现 reviewer 审阅，修复具体阻塞项后定向复验；不重复宽泛加固。
现场权限/编译/依赖失败保存证据并明确未完成 gate；不称完成真实采集。

可重现命令将随实现写入 runtime/README.md，包括 pip wheel .、pip wheel ./runtime、
隔离 pip install wheels、runtime capture/import/report/joint，以及正式 source 入口。

官方核验来源（2026-09-14）：
https://docs.nvidia.com/nsight-compute/ProfilingGuide/ （Replay、cache/clock、sections）
https://docs.nvidia.com/nsight-compute/NsightComputeCli/ （CSV/import/metrics/kernel selection）。

## 现场身份修订（独立复核通过）

同源两次独立进程提取发现基线 accesses.stable_id 改变，导致整个 bundle/context digest
不同；source/factory/specialization/PrimFunc 与规范 IR 保持一致。因此 capture manifest
使用独立 stable_source_digest/stable_context_digest（源码+入口选择+PrimFunc+规范 IR、
有效参数/输入/形状）；本次联合执行内重新生成完整 source_digest/context_digest 严格
校验给 binder，绝不覆盖旧 capture digest 再比较。此处不扩大修复根 stable_id 算法。
prepare 仅调用根 frontend/normalization/values，输出 tile/pipeline 索引，不运行成本；
prepare/joint 属于可选根包集成，capture/import/report 保持独立标准库。
