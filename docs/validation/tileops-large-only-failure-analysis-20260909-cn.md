# TileOps 大参数扫描：未形成有效比较的原因

状态：中途记录，扫描仍在运行；本文件不代替最终逐 case 表。
依据固定 TileOps `95ba6cae78856ec2f610535fde3d44df198d39e8`、当前扫描原始报告及运行时日志。
没有修改模型、TileOps kernel、数值容差或采集条件来消除失败。

## 1. 必须区分的状态

| 原因 | 已证明什么 | 不能宣称什么 |
| --- | --- | --- |
| 测试入口未到达 kernel | 捕获前停止或测试本来不执行 kernel | adapter 语义解析失败 |
| 无法取得唯一 PrimFunc | 桥接入口不能提供分析对象 | TileSight cost 不支持其工作量 |
| 模型不完整 | 给定输入下当前分析没有返回完整时间 | 实际 kernel 一定无法执行 |
| 捕获预算不足 | 预设输入副本预算不足 | H200 显存耗尽、kernel 执行失败 |
| 多个 GPU kernel | 一次 Python 调用对应多个 Activity | 选一个同名 Activity 即可代表整个 PrimFunc |
| 原测试数值断言失败 | 该输入/环境下没有满足其规定容差 | 可以保留时间作为有效精度比较 |
| 测量不稳定 | 当前样本没有满足预设稳定性条件 | 删除慢样本即可修正 |
| 仅缺模型时间 | 可以有有效 CUPTI 结果，但没有对应预测 | 误差为 0% |

原始 JSON 的 `comparison.status=insufficient_valid_sessions` 是比较资格，不是根因分类。
根因必须查原始测试阶段、捕获记录和 Activity；下表补充人工核对结果。

## 2. 捕获前的输入与环境问题

| Case ID | 入口 | 已核实原因 |
| --- | --- | --- |
| `4a050562e82d6991` | GEMM FP8 e5m2，M=N=K=8192 | 官方测试明确使用 `pytest.raises(ValueError)` 验证拒绝非 e4m3fn 输入，然后 return；pytest passed 是反例通过，不是 kernel 已运行 |
| `6799b0ccc046624a` | MeanPooling，seq_len=8192 | 参数构造将 seq_len 从 1000 改为 8192，但 offsets 仍为 `[0,100,300,600,1000]`；测试在调用 kernel 前被 `offsets[-1] == seq_len` 断言拦截 |
| `588b9f2bc28a76e3` | fused MoE，num_tokens=8192 | 测试导入 vLLM 时，其设备映射将 `CUDA_VISIBLE_DEVICES` 的 GPU UUID 当成整数解析，抛出 ValueError；发生在 pytest collection 阶段 |

MeanPooling 是本轮测例绑定没有同步更新关联元数据，不是用户 kernel 或 adapter 的语义错误。
以后若追加修正测例，必须给出新 case 和关联关系，不能覆盖这次失败。
MoE 是测试依赖的设备选择兼容问题；当前模型/采集使用 UUID 固定设备，没有在扫描中更改这个约定。
e5m2 反例不应充当实际 kernel 的性能覆盖；保留选中记录并明确它本来就不会执行目标。

源码依据：`tests/ops/test_gemm.py::test_gemm_fp8`、
`tests/ops/test_mean_pooling.py::test_mean_pooling_op`、MoE collection 的完整 vLLM traceback。

### 参数扩展也可能改变实际分派

历史测试与 kernel 的关联只是选择入口的线索，不能作为本轮实际类型。
r5 中途记录已有 11 个测例的实际类不在历史预期类集合中，例如：

- `09e08311a0a31a30`：预期 prefill wrapper，实际捕获 `GQAFwdWsPersistentCausalKernel`。
- `802dd0d894111a9d`：预期 Sub，实际捕获 Div，不能算作 Sub 的覆盖。
- `0207c7ddfb86f456`：预期 Conv1d，实际为 GroupConv1d。
- `84d3e78937f54885`、`2b4941e2042ae22b`：卷积实际分派到 Conv2d1x1 和 Conv2d。
- 两项 gated DeltaNet 实际分派为 RawCudaFlaStyle；四项平均池化实际分派到非 Spatial 类。

可能来自测试函数内执行多个 Op、参数改变选择条件或嵌套 wrapper。
最终统计严格使用实际捕获类；未触达的预期类仍保留，另有显式补充测例的则等待其真实结果。
这里没有把“返回了一个 kernel 的时间”解释成“预期的所有 kernel 均已覆盖”。
上述对应记录保存在 r5 汇总，见模型分析第 13 节的证据包。

## 3. BMM 采集预算：不是设备 OOM

`2dc2e4628bc21a2e`：batch=32，M=N=K=8192，BF16。
模型已生成 PrimFunc 和时间；CUPTI 桥接在准备独立输入副本时停止。

现有采集约定至少 5 次互不复用输入，副本预算为 16 GiB。
该测例仅五组输入就需要 42,949,672,960 bytes（40 GiB），超过预算。
异常来自 `_capture_count()` 的显式预算检查，还没有尝试进行这些副本的 GPU 分配。

所以它是 `capture_unavailable / harness budget`，不是测出了 OOM，也不是无法编译。
不在扫描中临时提高预算或改成热缓存复用；如后续改变条件，应单独记录新实验。

## 4. FP8 BMM：真实数值断言失败

`0da827b99fd6fcc9`：batch=8，M=N=K=8192，输入 FP8 e4m3fn，输出 FP16。
已观察到单 kernel Activity，但随后原测试的 `torch.testing.assert_close` 失败：

- 原容差 `atol=rtol=0.02`，本轮没有放宽。
- 536,870,912 个元素中 106,325 个不符合容差。
- 报告最大绝对差为 0.111328125；原始位置及数值保存在测试报告。

这里只能断定本次结果未通过测试参考，尚未区分 kernel 数值算法、输入分布和参考实现的责任。
该测例同时没有完整模型时间，两个问题分开保存；不能因为拿到了 CUPTI 就形成正式误差。

## 5. 同一个 Python kernel 对象仍可能产生多个 GPU kernel

以下均有完整 CUPTI Activity 证据，测量区间共调用目标 20 次：

| Case ID | 对象 | Activity 总数 | 每次调用的观察 |
| --- | --- | ---: | --- |
| `3fa057b5aaf3dc9e` | MLADecodeWsKernel | 40 | 两个 split GPU kernel |
| `e3d70f86f04d22d1` | GQADecodeKernel | 60 | Torch fill 与两个 split GPU kernel |
| `9be872923bc57b16` | MHADecodeKernel | 60 | Torch fill 与两个 split GPU kernel |
| `577b6be4b42200cb`、`10b418a920fe9e02` | MHADecodePagedWsKernel | 每项 40 | `mha_decode_paged_ws_kernel` 和 `_1` |
| `1d006e71ecf95a3e` | Conv1dKernel | 40 | `_conv1d_main_kernel` 与 Torch direct-copy Activity |
| `0dc1e9921c694685`、`df3a0df8b5dc6b0b` | Conv2dSymmetricKernel | 每项 80 | `_conv2d_symmetric_main_kernel` 及 `_1/_2/_3` |

桥接器已排除上层 Op 在进入目标调用之前的数据准备，但目标 Python 调用内部仍可含 Torch 工作，
也可由一个 JIT 调用产生多个 GPU kernel。因此 Op→Kernel、唯一 PrimFunc、单 JIT 调用三项检查
都不能单独证明最终只有一个 GPU kernel；最终必须看 Activity。

本轮不按名字筛掉活动、不求总和冒充单 kernel latency，也不拆分并修改模型。
这些测试即使数值检查通过，也不满足本轮单 kernel 比较合同。

## 6. 稳定性失败与模型缺失

`fcf9e27fe95d3b07` 的 Cumulative 三次测试均数值通过，Activity 数量及 GPU/频率也正确。
但是三次 `(p90-p10)/median` 约为 9.47%、8.04%、8.77%，均超过 5%。
完整样本显示同一 session 内时长在变化；不能只看三个 session 的中位数彼此接近，
就忽略 session 内部的失败。本轮保留原始时间，不形成正式误差，也不筛选末尾样本。

同理，AdaLayerNorm、Argreduce、BatchNorm 和一些 pointwise 已有稳定性失败记录，
最终逐 case 表以实际三次样本为准，不把它们归成编译或数值失败。

SparseMla 和两个 persistent GQA 则有三次有效 CUPTI，但当前模型时间缺失。
其具体数值和模型原因见[模型问题记录](tileops-large-only-early-diagnosis-20260909-cn.md#7-有实测但无模型时间仍单列)。

## 7. 原始证据

[失败边界证据包](../manifests/tileops-large-only-failure-evidence-20260909.tar.gz)
SHA-256：`9f63e7f7bd0ae7120f5e2d7bcb61e64816e227d784ccf21901e7cec9278ecfa4`。
包含 r4 原始 session 汇总、三项捕获前失败记录、BMM 预算和 FP8 数值 traceback、
新增多 Activity 项的捕获/测试/设备 JSON。完整 nsys/sqlite 仍在服务器，最终归档另列。

[固定版本上游源码](../manifests/tileops-large-only-upstream-source-95ba6cae.tar.gz)
SHA-256：`c35cdc8cc284a21850a140242e6ed63bee68a1b758a26003016b676c1558792c`。
由固定 commit 的 `git archive` 生成，包含 LICENSE、src、tests、workloads、pyproject.toml 和 constraints.txt。
新增扫描测例不在这个上游归档中，它们保存于本 repo 的 `tools/fixtures/` 并由每批环境身份记录。
该包补足早期诊断用源码压缩包缺少许可证的问题，没有替换或修改旧证据。

## 8. 模型未返回时间：区分语义、依赖顺序、动态次数和序列化

173 项已完成模型记录中，原始状态为 146 complete、12 entry_unavailable_or_multiple、
7 semantic_incomplete、5 kernel_not_reached、2 projection_unsupported、1 exception。
`semantic_incomplete` 是扫描器的汇总名称，不能解释成“所有这些 kernel 的 IR 都抓取失败”。

| Case ID | 实际对象 | 当前停止原因 |
| --- | --- | --- |
| `6298aece6ce54e87` | SparseMla | 已有 95 phases、110 dependencies，但 `unresolved_dependency_order` |
| `3fa057b5aaf3dc9e` | MLADecodeWs | 已有 100 phases、134 dependencies，但 `unresolved_dependency_order` |
| `f74c3fe4a0a1057a`、`09e08311a0a31a30` | Persistent GQA 两项参数 | 已有 phase/periodic 结构，但 `unresolved_dependency_order` |
| `0da827b99fd6fcc9` | BmmFp8 | 已有 91 phases、46 dependencies，但 `unresolved_dependency_order`；另有独立的数值失败 |
| `bb0d1e2cad86a438`、`1fed117ec1aad93c` | GatedDeltaNetRawCudaFlaStyle 两项参数 | `semantic_facts_partial`，已保留 TIR 与部分图，不是没有 PrimFunc |
| `577b6be4b42200cb`、`10b418a920fe9e02` | MHADecodePagedWs | source DAG 已标完整，但 native 组合遇到没有具体 trip count 的有限循环 |
| `21a66fd3a534b13a` | DaCumsum | provenance 构造的严格 JSON 拒绝非有限浮点数，未进入完整建模 |

前五项依赖顺序问题需要依据现有树、控制流和 carry 逐项定位；本轮没有放宽依赖验证来输出数字。
现有报告保留 blocking reason 和图计数，但没有序列化全部中间依赖推导轨迹，
所以目前不能声称已经确定是哪条 barrier/读写边导致失败。

两个 RawCudaFlaStyle 的实际对象仍是 Python/TIR kernel，不能因类名中有 RawCuda 就直接排除。
TIR 可见 `shfl_down_sync`、`shfl_sync`；当前显式调用语义表注册了 `tl.shfl_xor_sync`，
未找到这两个调用的对应项。这是明确需要核对/补充的调用语义范围，
但原报告只给出 `semantic_facts_partial`，不把它夸大为已经重放证明的唯一停止原因。
它们还有各自独立的运行时状态，不能用模型语义状态覆盖采集/预算失败。

MHADecodePagedWs 的 `n_tiles` 来自 GPU 输入 `real_seqlen_kv[bz]`，
再经过 ceil-div、split 和 min/max。输入 tensor 的 shape=(1,) 不等于知道该元素的值。
即使测例设置最大 KV 长度为 8192，也不能静默以它替代实际长度。
后续若需输出预测，应设计明确的数据值/场景参数绑定，而不是将动态循环默认成 1。
这些测例在运行时也有两次 GPU Activity，仍受本轮单 kernel 比较限制。

DaCumsum 的异常发生在 `_snapshot_and_census → Provenance → _freeze_strict_json_value`，
是 scalar metadata 中非有限值的编码问题，不是模型计算出 NaN latency。
pytest 的模型入口测试通过仅说明捕获插件记录了该异常；不能把日志中的 passed 当成建模成功。

上述记录均可在[173 项完整模型归档](../manifests/tileops-large-only-extended-model-20260909.tar.gz)复查，
其中保留 TIR、参数、异常 traceback 和原始状态；本节未重新编译或修改实现。

## 9. 新核实的运行时失败与稳定性原因

- `bb0d1e2cad86a438`、`1fed117ec1aad93c`：两个 GatedDeltaNetRawCudaFlaStyle 测例
  完成 JIT 编译后，由 `_capture_count` 拒绝五组独立输入副本：需要 43,961,548,800 bytes，
  预算为 17,179,869,184 bytes。和第 3 节 BMM 一样，不是实际 GPU OOM。
  这两项同时存在模型语义不完整和采集预算不足，不能合成一个原因。
- `21a66fd3a534b13a` DaCumsum：三次运行时测试均通过数值、单 Activity、GPU 身份和锁频检查；
  进程内 spread 分别约 6.12%、6.00%、6.00%，未满足 5%。
  它既有模型侧 metadata 编码失败，也有独立的测量稳定性失败，因此本轮没有有效误差。
- `3b46b4e172b8bf8e` MHCPre：一次目标调用产生四个 GPU kernel（`mhc_pre_kernel` 及 `_1/_2/_3`），
  同时官方数值检查失败：最小 cosine similarity 约 `2.612e-33`，要求 `>0.99`。
  编译日志有并行写入警告，但本轮未验证警告与数值错误的因果关系，不能据此直接判为数据竞争根因。
  没有关闭编译检查、放宽数值容差，也没有将四个 GPU kernel 相加作为有效单 kernel 实测。

[追加失败证据](../manifests/tileops-large-only-extra-failures-20260909.tar.gz)
SHA-256：`b382f668641cc46a93d039b515313dfd67fcaf4feca2b65756a4341254f15190`。
包含原始采集、测试、设备 JSON 和对应失败日志；模型原始资料见第 8 节的完整归档。

## 10. 9 月 10 日补充模型批次的两个未成功入口

27 个补充 case 全部尝试，25 个得到模型时间。以下两项没有模型时间，也没有进入本批 CUPTI 队列：

- `f70a02404e799032` / `MoePermuteAlignKernel`：捕获到实际 Kernel 对象，但 entry_status 为
  `multi_separable`、candidate_count=2。当前单一 PrimFunc 入口合同不替用户选择其中之一，
  记录为 entry_unavailable_or_multiple；不是语义解析或官方 TileSight cost 失败。
- `aa30291cd4e3907a` / 计划入口 `SSDStatePassingFwdKernel`：准备函数使用 num_chunks=8192，
  实际输入包含 1×8192×4×32=1,048,576 个元素，本来已经满足 8K chunks 条件。
  但通用大参数绑定又把用于校验元素总数的 `n_total` 从 1,048,576 改成 67,108,864，
  导致 `assert inputs[0].numel() == n_total` 在 kernel 调用前失败。
  没有实际 Kernel 对象被捕获；这是扫描测例参数关系不一致，不是 adapter 无法解析该 kernel。
  后续应区分独立规模参数和由其他参数推导的校验值；不能把所有名为 n_total 的参数都统一改大。
  本轮不修正测例后重跑，也不删除失败记录来掩盖该问题。

独立审阅通过的是基础设施和测例设计，不代表这两个实际执行入口必然成功。
保留这次发现，待全仓结束后一并决定入口选择合同和参数一致性检查的修改。

[补充模型完整原始包](../manifests/tileops-large-only-supplement-model-20260910.tar.gz)
SHA-256 `5a68c96add0553c7b85d76e132cb35c084b403d641ff4a79eb74a3a446f76e33`，
包含 27 个 case 的日志、参数、输入准备、模型报告及可取得的 TIR，未过滤失败项。

## 11. 补充分派测试的计时范围与正确性范围

以下三个 case 的第一次实际捕获均产生 40 条 Activity，对应 20 次调用，
同时包含目标卷积 kernel 和 Torch `FillFunctor<c10::Half>` 的逐元素填零 kernel：

| Case ID | 实际目标 | 官方测试 |
| --- | --- | --- |
| `15fed821695b011d` | Conv1dPointwiseKernel | test_conv1d_dispatches_kernel[pointwise] |
| `00d5443f3347278c` | Conv2d1x1Kernel | test_conv2d_dispatches_1x1_kernel |
| `8c0be9b28cff0dba` | Conv2dKernel | test_conv2d_does_not_dispatch_1x1_kernel_with_padding |

三项 test_passed 均为真，但 single_kernel_activity_verified 为假，未计算正式误差，
也没有按 kernel 名字删除 Torch Activity 或把两项加总成单 kernel 时间。
目前只能证明额外 GPU 工作进入了被捕获调用，不能未经进一步核对断言它来自 Op.forward 或哪一层分配。
这属于运行时隔离合同的限制，不是模型未能返回卷积时间。

还有独立限制：固定的 `tests/ops/test_convolution.py` 中，这三个测试调用 Op 后只断言
`isinstance(op.kernel, ...)` 或其否定，没有和参考输出进行数值比较。
因此“原官方测试通过”不应写成“数值正确性验证通过”。
当前它们已经因多 Activity 被排除，不影响正式误差统计；未来若改善隔离，还须补充正确性测试。
同一模型源码不变，不在本批中添加新的参考检查后重测。

## 12. 补充批次的多 Activity 和稳定性限制

- `f177f7b91bfed60c` / GQADecodePagedKernel，KV 长度 9216、page=192：
  单次捕获的 20 次调用产生 180 条 Activity，包含 Torch reduce/fill/copy、CUB scan，
  以及 `gqa_decode_split_kernel` 和 `gqa_decode_split_kernel_1`。
  因而既有调用内数据准备，又有两个目标 GPU 程序；不能把 4.720 µs 的模型时间和整段总耗时比较。
  当前桥接器能捕获 class，但尚不能把这个复合调用分解为分别独立测量的 GPU kernel。
- `216605eece2c5e83` / LogicalAndBoolStorage 广播测例：三次进程内 spread 为
  6.82%、6.98%、4.44%，只有最后一次符合 5% 要求，未形成正式误差。
- `93ea289162e4cd57` / NeBoolStorage 大向量：三次 spread 为
  5.34%、5.39%、3.66%，同样只有一次有效。
  两组的测试、GPU 身份、频率和单 Activity 检查通过；不把采样稳定性问题记成模型不支持。

上述是已结束的对应 case 结果；该补充批次其余 case 继续执行。失败原始记录保留，不追加择优重测。

补充批次现已结束，另有两项未满足稳定性：

- AdaptiveMaxPool2dWithIndices `fc852ce949046d1f`：三次进程内 spread 为 7.74%、8.29%、8.04%，
  三次均无效；模型读取次数的问题独立记录在误差分析第 33 节，不用不稳定时间生成正式误差。
- BatchNormFwdInfer `c98faca4fb092158`：spread 为 5.76%、5.47%、4.13%，只有一次有效。
  对应 TIR 为 64 CTA、每 CTA 一通道，l_tile=256 已进入 Work，未作为有限循环再次执行。
  模型 18.309 µs，原始 session 中位数 26.095–26.384 µs，不能用后两者直接给出正式误差。
  没有证据把本项归为池化那种重复次数错误；少量 CTA 下的服务和完成组合保留待查。

这两项的测试、单 Activity 和设备/频率检查通过；本轮不因接近 5% 而放宽阈值或追加择优重测。

## 13. 最后两批：入口限制、参考精度与没有模型的有效实测

- `eae0691bd34e18f6` / GQABwdWgmmaPipelinedKernel：已经捕获唯一入口，
  但构建 Work 时抛出 `source Work requires a complete SourceDAG`。
  该路径没有把更早的阻塞细节完整保存到结果中，不能从这条异常猜测唯一语义根因。
  三次 CUPTI 中位数 359.6775、360.446、360.1895 µs 均有效；没有模型，故不计算误差。
- `68ed6b2f816eb54f` / FlashAttnBwdPreprocessKernel：模型 9.966636 µs，
  运行时数值检查失败。TIR 先进行 FP16 的 `o_frag * do_frag`，然后转 FP32 归约；
  桥接测例参考先把两个输入转 FP32 再乘。21913/32768 元素不满足 1e-4 容差，
  最大绝对差 0.00704956。参考与实现的乘法精度合同不同是明确待核对因素，
  不能直接认定 kernel 错，也不能放宽容差把结果算成有效计时。
- `a2bd4d43525dba21` / MHADecodePagedKernel：模型 6.298548 µs，测试通过，
  但捕获到多条 Activity，不能当作单 kernel 对照；保留原始列表。
- `dbb5bee97a6fe48c` / dense sliding-window GQA：模型 11.525538 µs，
  原始中位数 17.536、17.552、17.600 µs，spread 为 7.299%、6.381%、6.545%；
  无有效正式误差，不追加择优测量。
- `9e68e26cfa5748ba` / DeltaNetDecodeRawCudaFlaStyleKernel：源 DAG 为 partial，
  原因 `semantic_facts_partial`；保存 33 phases、26 dependencies、2 carries，
  但不返回完整 latency。三次有效测量汇总 193.791 µs，不能算成模型误差。

最后两批其余入口失败按 case 保存：

- `099a94df76ce4f37`（packed/sliding varlen）、`6f47c2de6df50f13`、
  `5ed5c9e2ab13a2b1`（persistent grouped GEMM）：捕获包装对象但 builder opaque。
- `a0a916665cde14c9`、`ae382e443e551ea5`：多 kernel 不可分离入口。
- `5a07f640c02acb76`、`2d62fd8e2b790858`、`f8eb27b461132775`、
  `12cdb3cae218cdc9`：paged KV / FP8 / RoPE 包装入口未解析为单个可分析 PrimFunc。
- `02793b76f5d5b011`（MoePermuteNopad）、`5de8f0bc2eada055`（SharedExpertMLP）：
  同样未获得单一分析入口。

这些是桥接入口的覆盖限制，不等于 TileSight 无法分析对应数学操作。
本轮没有为这些类增加模型特例或重新挑选能够通过的参数。
