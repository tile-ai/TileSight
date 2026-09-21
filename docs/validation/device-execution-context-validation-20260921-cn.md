# DeviceExecutionContext 实施与验证记录

日期：2026-09-21。工作树基线 `experiment/middle-ir-semantics` / `7172e15`。未 commit/push。依据 [v0.3 方案](../plans/device-execution-context-plan-20260921-cn.md)；独立审阅见 [代码审阅记录](device-execution-context-code-review-20260921-cn.md)。本文保留失败与尚未验收部分，不能仅凭源码审阅结论宣称端到端通过。

## 实施边界

正式 API 的 `prepare_source_file/prepare_source_primfunc` 保留原 builder、IR module 和编译配置，调用同一次 `lower_to_host_device_ir`，捕获 `LowerTileOp` 前逻辑 IR 和返回的最终 host/device IR。捕获点已在 `InjectSoftwarePipeline` 和 `LayoutInference` 后，不只是 PipelinePlanning 后。只有规范化后的本次中间树用于逻辑建树；late lowering 失败不再转用旧 get_tir 路径。`profile_prepared_source` 供 API、examples、CLI、tools 与 joint 共用。

执行环境保存 kernel 级归属、grid/block/cluster、最终 dynamic pool 与独立 static/barrier allocations、WGMMA 正证及逐字段来源。成功 lowering 且唯一归属时，缺证/暂不支持字段可沿本次中间层估计，保留原因；共享容量不能证明不重叠时整组回退，不把逻辑 buffers 再加到 dynamic pool。冲突、多 kernel 不明归属、输入改变仍拒绝。

成本模型与旧驻留策略保留；1024 bytes 是单列模型 margin，不是编译 shared 事实。WGMMA 正证只影响现有 kernel 级驻留策略，不赋给每个操作；无正证仍允许原中间层机制假设。观测必须先匹配 V3 配置/源/IR/driver receipt，之后才沿原策略覆盖容量，且不再叠加模型 margin。旧 V1/V2 只用于旧报告，不能冒充新版同配置观测。live runtime_arguments 仍可作为模型输入，但本轮 JSON joint 身份边界明确拒绝，不能通过删除 entry 字段绕过。

没有接线 copy 操作来源、最终新增同步、寄存器/spill 推断、旧 physical_overlay。R2a active/unknown emit_arrive 和 managed copy 缺证明仍拒绝，inactive 豁免未改变。公共 capture 不调用 codegen/NVCC，未进行 GPU 执行，也未将生成 CUDA/PTX/cubin 用作分析证据。全仓扫描暴露了下述 builder 意外编译边界事故，不能宣称整个扫描从未调用 NVCC。

## 环境与最小 preview 兼容更新

远端独立工作目录：`tileops-dev:/home/ang.gao/device-context-20260921-JWu6ay`。Python：`/home/ang.gao/tilesight-source-venv-final-gvyoKK/bin/python`；固定 TileLang 实际源码：`/home/ang.gao/workspace/tilesight-gemm-h200-goal-20260825/tilelang-v0.1.12-src`。

`TILESIGHT_SOURCE_ROOT=/home/ang.gao/tilesight-preview-20260920-r29R3c/upstream`，已核对 revision `7dd2179f0e8f89039cd1296b184750cde759fa5d`。使用其 DAG/model_native，未迁 Program/analyze，未用旧 `48e415` 验收。环境设置 `CUDA_VISIBLE_DEVICES='' V2P_NUM_SMS=132 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src:.:runtime/src`。

已将 capability owner 中 repo/revision 和 capability ledger 的相同身份及对应 payload digest 纳入本地工作树；这是用户授权的最小兼容差异，不包含公式、资源常数或历史远端其他覆盖。此前逐 Python 文件内容比较（忽略换行）表明历史运行目录对本地 HEAD 的未对齐 Python 差异仅此两行；ledger 单独比较。原始对照文件留在本地临时 `device-context-audit/{base,remote}`，不修改历史 adapter-experiment。

最终本地/远端 47 个修改或新增 Python 文件及 capability ledger 的 SHA256 全部逐字节相等，清单归档相邻 inspection 的 `device-context/final-local-remote-sha256.json`。其范围含最终定向测试对应产品/测试版本，以及之后仅用于归档对照的 diagnostic utility 和扫描说明文字修正；不包括文档，也不把最后版本 hash 替换到先前全仓 manifest。

## 两组真实正式入口代表例

第一组是与原 R2a 记录完全相同的固定 case，远端 `formal-fixed-representatives/results.json`。四项全部通过新公共入口，Work compute/access partial 均为 0；独立审阅逐 case 比较中间 IR SHA256 和 latency 均精确相同。

| 固定 case | threads | dynamic bytes | 独立 barrier bytes | latency (µs) |
| --- | ---: | ---: | ---: | ---: |
| gemm-ws-f16-8192 | 256 | 163840 | 64 | 2356.0859203220186 |
| gqa-ws-f16-s8192-h16-kv4-d128 | 384 | 196608 | 72 | 856.0179174004867 |
| gelu-regcopy-bf16-67108864 | 128 | 0 | 0 | 71.23139047619047 |
| sum-simple-f16-8192x8192 | 256 | 16384 | 0 | 36.04919999999999 |

第二组是 examples 本身的 public file API 配置，也均 complete，但不能当作上表的同配置比较：

| example | threads | dynamic bytes | 独立 barrier bytes | latency (µs) | 原始 model 路径（远端工作目录下） |
| --- | ---: | ---: | ---: | ---: | --- |
| GEMM | 256 | 98304 | 48 | 3302.427094456787 | formal-examples-gemm-r2/gemm/model/model.json |
| GQA D64 | 384 | 98304 | 72 | 516.8973663419234 | formal-examples-gqa-r3/gqa/model/model.json |
| GELU | 128 | 0 | 0 | 71.23139047619047 | formal-examples-gelu/gelu/model/model.json |
| Sum | 128 | 32768 | 0 | 36.62140952380952 | formal-examples/sum/model.json |

examples Sum 的 block_m=2 / 128 threads / grid 4096，而固定 R2a case 是 block_m=1 / 256 threads / grid 8192；36.6214 与 36.0492 的差异不能归因为本轮执行环境改变。新环境将 Sum 输入/workspace 的同一 32768-byte 池只计一次，已保留前后驻留容量记录。GEMM stage 数和 GQA D64 也与固定代表不同。compact summaries、本地 fixed results 和 Sum 驻留对照位于相邻 `gemm-lowering-inspection-20260921/device-context/`。

保留了先前真实失败尝试：GEMM Python 构造参数与内部轴同名、GQA PassConfigKey 字符串化和增加执行环境后 quantity_context digest 陈旧。分别修复为通用构造输入/实际外部 scalar 身份区分、Enum.value 规范化、只更新模型 identity 而不改变逻辑 Work/值解析；不靠 m/n/k 名字特例，不改成本期望掩盖失败。

## 测试与全仓进度

远端已有原始 XML：

- `device-context-contract-regression-tests-final.xml`：97 passed（22 execution 合同、25 R2a、15 managed copy、12 residency、16 identity、7 driver）；该轮早于最后补丁，不能追认为最后版本覆盖。
- `device-context-middle-ir-regression-tests.xml`：10 passed。
- `device-context-targeted-tests-joint-fixture.xml`：24 passed，7.05 秒。真实 CPU lowering + 合成 observation/receipt，并实际执行 joint 重算；不是真实 GPU observation。
- 最后同步后的 `device-context-final-contract-regressions.xml`：101 passed，9.92 秒（26 execution 合同、25 R2a、15 managed copy、12 residency、16 identity、7 driver）。包含第六轮内嵌 host 冲突/一致正例、三层 flags 顺序与 runtime helper mock 只传一次，以及实际 CPU lowering/synthetic joint。原始 XML 同时归档相邻 inspection 的 `device-context/final-contract-regressions.xml`。它证明末补丁定向 gate，不改写冻结全仓版本。

本地全套首次真实 gate：1473 passed、251 skipped、14 failed、209 subtests passed，329.20 秒。原始 XML：`C:/Users/AG/AppData/Local/Temp/device-context-local-suite.xml`。失败未删除：包括无 TileLang 的 3 个测试缺 skip、类型注册导出/报告 TypedDict 未同步、旧接口 mocks/包装结果断言。修复后相关 9 文件定向 gate：92 passed、46 skipped、71 subtests passed，11.63 秒；原始 `device-context-local-repaired-subset.xml`。TileLang 缺失 skips 不作为编译路径成功证据。

最后仅重跑一次本地全套：**1484 passed、255 skipped、0 failed、280 subtests passed**，314.40 秒。原始 `C:/Users/AG/AppData/Local/Temp/device-context-local-suite-final.xml`，并与首次及定向 XML 一起归档相邻 inspection 的 `device-context/local-suite-{initial,final}.xml`、`local-repaired-subset.xml`。两个 warning 分别是既有 TestEvidenceKind 类收集告警和 xunit2 record_property 告警。此处“全套通过”限定本地可运行测试；255 skips 明确保留，尤其不是完整 TileLang/GPU 环境全测。真实 TileLang 路径依靠上述远端 101 项及正式代表/扫描证据另行验收。

全仓 `formal-full-scan` 使用 4 个 CPU worker、每 case 360 秒，272/272 完成：194 complete、34 unsupported、41 failed、3 timeout。原始 results/summary/manifest 在远端该目录，并归档到相邻 inspection 的 `device-context/full-scan-{results,summary,manifest}.json`。扫描期间远端代码冻结；本地随后 host 合并/flags 顺序/反射及上述 contract/test 修复不得无说明追认为扫描源码。

78 项非 complete 分层为：23 R2a 请求未证、11 其他 native unsupported、14 多 device kernel 归属不明、14 middle census 缺节点、4 builder 提前编译、2 import 查询 GPU、3 Work 报告失败、2 必要 Work count 不可解、1 语义 bundle 验证失败、1 真实 lowering 约束失败、3 timeout。未通过项原始错误保留，不通过回退旧树或放宽 R2a 改成成功。

对历史 pre-R2a 实验 272 项结果（191 complete）的逐 case 比较另存 `full-scan-comparison.json`。共同 complete 的 190 项 latency 精确相同；唯一 lost complete 为 `engram-fwd`，如今明确拒绝多 device 归属；新增四项 complete 为 deltanet-bwd-parallel、gdn-bwd-parallel、gla-bwd-fused、moe-align-count。两轮不是同一语义版本，净增 3 不能证明本轮全部正确；严格同配置验收使用上文四固定代表及合同测试。

### 全仓 builder 边界事故

四个上游 factory 在返回 JIT/PrimFunc 前内部调用 TileLang JIT 编译：`gdn-prefill-blocksolve-A-bthd-tl-s8192`、`gdn-prefill-chunk-local-cumsum-bhtd-tl-s8192`、`gdn-prefill-chunk-local-cumsum-bthd-tl-s8192`、`gdn-production-blocksolve-no-gate`。其中两个 cumsum 进一步触发 NVCC，因默认 sm_50 不受支持而失败，另两项在 LayoutInference 约束检查失败。这发生在 `get_tir` stage、公用 paired capture 之前；异常日志带有生成源文本，统计摘要自动收录了异常原文，没有据此推断或改写模型。GPU 隐藏并不能阻止离线代码生成。发现后已经向主会话报告，停止重跑这些未防护 builder；不删除原始错误、不把失败当作未发生。

另两个 import 查询 GPU 失败为 `gdn-production-chunk-offsets`、`gdn-production-fused-gdr-s8192`。这六项均记录为入口未支持，不补可运行硬件假设。按主会话指示，本轮不扩展任意 Python factory 的通用 guard/sandbox，也不按 case 名添加产品特例。通用防护留待单独讨论：普通 sys.setprofile 回调抛异常会被 Python 清除，不能提供可靠禁止编译保证；BaseException、线程、原生调用与 GPU 查询也需要明确边界。当前 source-only 文档描述公共分析流水线本身，不是任意用户 Python 的隔离承诺。

## runtime/joint 尚未完成的验收与原 review 差距

Sum 两个 fresh CPU 进程的 manifest 精确 identity 相等（`manifest-probe-sum-{1,2}.json` 与 comparison），没有删 layout、放宽 IR hash 或使用近似匹配；跨进程 capture cache 仍关闭。这不是所有 kernel 的确定性证明，也不是旧观测迁移验证。

本轮未开展成功的真实 GPU 执行、新 driver receipt/NCU observation 和端到端 joint 验收；上游意外 NVCC 尝试见事故段。合成 fixture 覆盖拒绝配置/launch/shared 冲突和同 prepared 覆盖策略，不代替该剩余硬件验收。manifest 后续系统整理、旧观测迁移和更广 kernel 的 fresh-process 稳定性留作后续，不在本轮扩展设计。

对原审阅建议逐项说明：pre-LowerTileOp tap 已位于 Planning、SoftwarePipeline、LayoutInference 后；最终 postMergeShared 池已用于 kernel 级容量；postLowerTileOp 只接 kernel WGMMA presence，未完成逐 operation instruction 分类，也未退役 compat._select_gemm_instruction；shared merge 的活跃期复用不是寄存器活跃期分析或完整 occupancy 求解。没有用 set_max_nreg/local 数组当真实寄存器或 spill。不能据本轮交付声称上述后续课题已经完成。

## 交付结论

v0.3 范围内实现与最小 preview 身份兼容更新完成，独立审阅为限定 CODE PASS；本地可运行全套与远端 101 项合同 gate 通过。冻结版 272 项均完成尝试，不是全部模型成功。真实 runtime/NCU/joint、明确未支持入口、逐操作机制/来源和完整驻留求解不在已通过结论内。工作保留在本地可审阅改动中，未 commit/push；没有改变主会话独立 copy 实验仓库。
