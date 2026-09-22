# 当前支持边界

当前说明基线为 `87f6ae2`（2026-09-22 集成版）。历史冻结数值不是当前模型输出，也不是新一轮全仓 GPU 精度验收。

## 本轮新增与未完成项

| 项目 | 状态 |
|---|---|
| 默认解析输入 | `LowerTileOp` 前中间 TIR；可靠的最终 device 信息补充执行环境 |
| 可选 device 信息失败 | 保留有效 middle 分析；不代表中间层任意未支持结构均放行 |
| 高级 IR | Python 接口已接通，使用 lowering 前快照和同一官方成本后端 |
| 自动选择 | Python 接口已接通，按登记原因选择完整路径；native 原因码仍待补齐 |
| 新路径与报告 | JSON、HTML、Perfetto 已有选择信息；CSV 路径字段尚待补齐 |
| 新路径与联合分析 | 新版请求的 manifest/runtime 编排未完成；high 不具备联合反馈资格 |
| 四个原 example | middle/high 均 complete，八份模型报告；不是八个不同 kernel 或精度验收 |
| 固定 54 middle 专项 | 尚未完成最终全量验收，历史检查点 31 complete / 18 unsupported / 4 failed / 1 timeout |
| 高级 IR 全仓 | 中央 273 case 扫描进行中，尚无最终通过率；不是 273 个独立 kernel 声明 |
| GEMV 输出语义修复 | 独立工作区两原例已 complete，待代码审阅和合入，不属于本页实现基线 |

历史 240/272、137/191 不能与本轮混算。当前不新增替代测例来覆盖非法原配置；发现 kernel/config 本身问题，保留原项及原因，单列跳过。

## 模型

- 主要入口分析Python/TIR，使用固定版本TileSight官方H200能力。一次处理一个明确选中的kernel，不自动拼接算子发起的多个kernel。
- 语义、phase/依赖、Work、访问与数量证据都需达到相应路径的条件。缺失证据、未支持结构或成本投影会在结果中体现；不保证每个能构建TIR的kernel都能给出完整latency。
- 输入数据影响工作量时，需要明确输入值证据。未知数据相关条件不能伪装成静态常量。
- 现有缓存/流量、有限与周期调度能力受原实现边界限制；不承诺预测所有bank conflict、访存冲突或实现质量损失。
- 时间是模型估计，不是实际执行测量；误差需要同身份、同计时范围和可核对环境的独立实验判断。

### 最近的参数与同步修复

- 冻结容器与输入表按正式接口转换，不因 list/tuple 表示差异误判数值不一致；外部标量按 PrimFunc 参数身份绑定，不按变量名猜用途。
  参数身份及回归范围见[验证记录](validation/scalar-parameter-identity-binding-20260916-cn.md)。
- `mbarrier_arrive` 的实际参与线程与 actor 总人数分别保存，支持本轮明确的子集通知；不代表任意子集工作量、私有状态或集体异步操作均已支持。
- `async_scope=1` 保留精确操作归属，支持直接同 dtype 的 global 读到 shared 写；noinc 通知关联此前复制完成，不把兄弟操作误归入作用域。
- 这些修复不保证整个 kernel 获得 latency：相关多维地址、读取版本或后续同步仍可能不完整。未证明的 persistent 初始通知保持不支持，不通过改代次或补造依赖消除错误。

早期依赖验证见[依赖和控制记录](validation/source-dependency-control-closure-20260916-cn.md)，当前整合见[2026-09-22 记录](validation/parallel-ir-coverage-progress-20260922-cn.md)。历史累计数不是本轮全仓重跑结果。

### 已有的有限与周期分析能力

- Shuffle目前支持已明确识别的index/down/xor/up、32位值、完整mask及合法常量width，采用官方CUDA通用吞吐近似；不是shuffle专用通信延迟定标。未知签名仍保留不支持状态。后续加入的up和tile atomic支持范围见[发布验证](validation/source-semantic-closure-release-20260916-cn.md)。
- 同一线程私有存储的固定分支、直接地址读取归属及有证据的整数地址不相交已接入统一依赖查询。BMM FP8和TopK原有未定依赖已消除。
- **非均匀 CTA 尾部已有受限支持。** 固定输入中 `132*w + bx < 16384` 经通用结构解析分成 16 个 125 轮 CTA 和 116 个 124 轮 CTA；FP8 BMM 正式 Python 文件入口已得到 8.124261060 ms 的有限候选时间。当前组合要求单波、1 CTA/SM 及可证明的跨 CTA 数据独立，不按 kernel 名称识别；不提供周期 II 或最优性承诺。非均匀类的 runtime 访存反馈仍未支持，见[验证记录](validation/nonuniform-finite-pipeline-20260914-cn.md)。

具体结果、输入身份和审阅记录见[shuffle验证](validation/source-shuffle-20260914-cn.md)及[依赖修复验证](validation/source-dependency-closure-implementation-20260914-cn.md)。本轮没有进行新的CUPTI精度比较。

## 报告与 runtime

source 结果可转成统一视图和 HTML/CSV，并可导出已有调度证据到 Perfetto。`runtime/` 是已实现的独立 NCU 包，支持采集/导入、独立报告及显式联合分析；不再只有占位 Protocol。旧 root 包中的兼容 runtime 类型不代表当前 NCU 产品入口。

此前已有真实观测及联合重放记录，按各记录的原版本、测例和采用范围解释，不属于 `87f6ae2` 新路径的真实联合验收。已采用的执行容量、DDR/L2 读写流量与未采用项目分别记录。内核级观测按模型需求比例分配到 phase 属于建模假设，不是 NCU 测得了 phase 时长；spill 归属等不支持项仍仅报告。见[runtime 使用说明](../runtime/README.md)、[2026-09-14 历史代表例验证](validation/runtime-representatives-20260914-cn.md)及[有限发生次数进展](validation/nonuniform-finite-pipeline-20260914-cn.md)。

仓库里的 CUPTI 全仓扫描仍是实验工具，与 NCU 产品入口分开。历史扫描计数和 complete 数量都带有各自的版本、输入和分母，不能作为当前全仓支持率或误差承诺。

## 环境与验证范围

包声明Python >=3.10；本次本地合同测试在Python3.14运行，不等于每个版本、平台和TileLang组合均做过kernel执行测试。参考分析环境为TileLang0.1.12及TileSight `7dd2179f0e8f89039cd1296b184750cde759fa5d`，运行分析前需准备兼容依赖。

先前目录迁移曾用不可变小型输出、真实172-phase GQA图以及针对性Work/成本差异检查保持行为；这不是本轮重新执行的证据。本轮合同、四例和跳过原因见集成记录，全套回归与隔离安装仍待最终合入后验证。

具体迁移证据见[阶段记录](refactor-20260911/progress.md)，过往覆盖和测量见[历史索引 (frozen history)](https://aisw.aigcic.com/aisw/infra/kt-tilelang/kt-tilesight/-/blob/5fe53208f260e3da1734a34519745f552832474b/docs/archive/README.md)。两者都不能代替你当前输入的结果状态。
