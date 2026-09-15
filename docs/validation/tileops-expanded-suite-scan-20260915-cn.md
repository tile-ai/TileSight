# TileOps 显式测例扩充与全清单扫描

## 本轮范围

工具与 runtime 接线已发布于 `49784bd`。本轮不修改模型、TileSight 或上游 kernel，先扩充中央测例表，再运行新批次。

固定 TileOps 版本为 `ec7637d9bc886aceb861a4c99782ac9b42c614cf`。第一批清单包含 183 个 manifest Op、243 个 Kernel 类声明（包括基类）、228 个 Op/kernel 关联。后续核对 `ops/moe/staged.py` 中的实际 Kernel 包装类后，声明总数修正为 244。这三个分母不同，不能将类声明数当作可执行测例数。

第一批冻结时有 43 个显式测例，关联 36 个 Kernel 类声明：

| 分组 | 测例数 | 选择及参数 |
|---|---:|---|
| 原五例 | 5 | WS GEMM、WS GQA、Sum、GELU、GroupNorm，保持原参数 |
| unary regcopy | 26 | BF16，67108864 元素，128 threads，16 元素/thread |
| reduction 变体 | 6 | Mean/Amax/Amin/Var/Std/VarMean，FP16，8192×8192 |
| softmax/logsumexp | 3 | 独立 single-stage kernel，FP16，8192×8192 |
| LayerNorm/RMSNorm | 2 | 独立 kernel，FP16，8192×8192 |
| BMM | 1 | batch=2，M=N=K=8192，FP16，128×128×64，3 stages |

`cases.yaml` 是参数、输入、来源及构建入口的唯一清单。上述选择是测试选择，不声称等于 Op 默认分派。多 kernel Op 的某个子 kernel 成功，不表示该 Op 的其他子 kernel 成功。

新增 unary 构建准备只注册原文件的静态 `op_func`，随后调用原 `_make_unary_regcopy`；不复制算式，不调用 Op.forward 或会自动编译的 Kernel 构造函数。输入配方 `uniform` 在此明确表示全张量填同一常量 `value=0.5`，不是随机均匀分布。这保证 log/sqrt/reciprocal 等输入合法；仍是特定输入场景，而非数据分布精度验证。

## 执行与记录

1. 独立审阅新增 fixture 对应的原始函数签名、输入 ABI 和构建准备，冻结代码版本。
2. 183 GPU1，H200，1500/3201 MHz。重新检查空闲；模型进程隐藏 GPU，runtime 串行运行。
3. 新目录运行所有已登记测例，分别记录 source/model/compile/NCU/joint/CUPTI。NCU 使用 application replay、cache-control none；CUPTI 使用 20 次 kernel activity，不使用 CUDA Event。
4. 全源码清单每行保留对应 case 或缺口。未登记的条目明确记为 `fixture_missing`，静态映射不清记为 `source_mapping_unresolved`，不能记为模型失败或成功。
5. 输出纯模型和联合模型对 CUPTI 的误差，以及被采用和仅用于报告的 runtime 观测。原始 NCU、CUPTI、参数、环境、身份信息保存在独立实验目录。

独立审阅已通过（CODE PASS），30 项工具合同测试通过。审阅核对了 26 个原始 unary 函数以及其余 12 个新增 factory/JIT 签名、输入和输出位置；43 例源层构建及模型消费已经确认，runtime 编译与采集仍在进行。GeluTanh 作为 GeluFwdOp 的显式额外 leaf 登记，但 manifest 没有对应的精确 kernel_map 关联；不将其声称为默认分派覆盖。

## 全清单补充进度（2026-09-15）

中央表补齐到 272 条显式测例。228 个 manifest Op/kernel 关联均有至少一个对应的实际 leaf；23 条原始路径/符号差异已核对并保留原声明及正确来源。244 个类声明中 221 个已有测例，23 个不能独立构造（5 个 ABC 抽象类、18 个未实现 hook 或未绑定 callable 的协议基类），仍保留声明行、源码证据和 `not_independent_kernel` 状态，不计作模型不支持。

最后 50 类经独立审计后，7 个实际共享 leaf 的具体类增加来源关联，20 个真正缺测例的具体类补入 23 条 case（包括拆开的 MHA 两个 leaf 和额外 convolution factory）。另补 3 个广播分支及真实 Gated Production 非分区场景的 3 个 leaf。原始数值配方和 ABI 均保留；这不是扫描时按名称过滤或修改源码。

“关联有测例”不表示完整 Op 或其全部分支均已测试。多 leaf 包装类仍需列出实际 leaf；bool-storage 与整数 bitwise 等不同 ABI 不共用结果。两个 paged-decode 候选的 `split_length` 经独立审阅确认是只读分片长度，已修正为 512/2048 并与模型输入值绑定，不再按零 scratch 处理。这两例尚未执行，不涉及修改已采集证据。

| CPU 源层批次 | 已尝试 | 得到模型 latency | 未完成 |
|---|---:|---:|---|
| 第一批冻结 | 43 | 43 | 0 |
| reduction/norm 补充 | 24 | 22 | 2：Cumsum/Cumprod 语义不完整 |
| convolution/pool/elementwise 补充 | 67 | 65 | 2：Conv2dSymmetric、Conv3dNDHWC 的多 launch domain |
| linear/GEMM/MoE/attention 等补充 | 109 | 进行中 | 不预判成功 |
| 最后 20 个具体类及替代 factory | 23 | 进行中 | 不预判成功 |
| 广播及 Production 补充 | 6 | 待执行 | 导入时 GPU 查询等上游条件明确记录 |

上述四项失败均保留原始源码和分析错误，未修改模型或 kernel。第二、第三批证据目录为 `candidate67-model/`、`candidate134-model/`；第四批为独立 `candidate243-model/`，模型子进程同样隐藏 GPU。

第一批 43 例 runtime 继续使用原冻结版本和独立目录，与补表不混用来源。本文记录时已有 23 例完成 NCU、正式联合模型及 20 次 CUPTI，第 24 例进行中；尚不能给出全仓性能误差结论。NCU `partial` 指部分指标不可用，不等于 kernel 采集失败；各项采用/仅报告状态保留在每例 selection 中。最新进度以实验目录 `runtime-results/progress.json` 为准。

共享 fixture 合同及广播、声明排除的增量已独立审阅通过（CODE PASS），39 项工具测试、Ruff F 检查通过。该审阅不等同于 272 个测例都已实际执行。两轮新增已完成模型证据包保存在本地 `tileops-candidate134-model-complete-20260915.tgz`；未运行的 optional partition 等场景继续保留候选说明，不能声称所有内部配置分支穷尽。

## 已完成的第一批模型扫描

冻结版本 `48e40920fe50f3cc218d1a604c1cd5941217f445`，在 183 的既有 TileLang 0.1.12 环境运行。官方 TileSight 为 `48e4158459bee5df830ae4ab7dda541edaa3dc4d`。模型子进程隐藏 GPU，禁用 TileLang 缓存。

43 个测例全部完成模型分析并输出有限 latency；此结果仅证明这些显式输入可建树和被模型消费，不是数值正确性或性能误差验收。

| 测例 | 模型预测（µs） |
|---|---:|
| GEMM | 2191.467054 |
| GQA | 817.974222 |
| Sum | 36.0492 |
| GELU | 71.231390 |
| GroupNorm | 4.51 |
| BMM | 7508.394482 |
| Softmax / LogSoftmax | 72.0896 |
| LayerNorm | 72.0984 |
| RMSNorm | 72.094 |

完整 43 行结果及对应参数在 `model-results/results.csv`、`results.json`，单例目录保存 manifest、原始 TIR、正式 profile 和日志。远端根目录：`/home/ang.gao/tileops-expanded-scan-20260915-4ooxfDCX`。

模型证据包已复制到本地 `C:/Users/AG/新建文件夹/tileops-model43-results-20260915.tgz`，SHA-256：`7da5c3a90598729fcb204c7c2e7d66bcd02761b13fd047ac15a15704c5c35828`。

第一次综合批次在 GEMM 模型成功后发现其他用户的 CI 占用 GPU1，按规则停止，没有采集 NCU/CUPTI；证据位于 `results/`，不覆盖。待 CI 结束后，在新 `runtime-results/` 复用上述模型产物继续正式 probe/capture/joint/CUPTI 命令。恢复脚本位于实验目录，不修改产品或模型；原模型目录保持不变。采集仍在进行，尚无本轮完整误差结论。
