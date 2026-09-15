# TileOps 显式测例扩充与全清单扫描

## 本轮范围

工具与 runtime 接线已发布于 `49784bd`。本轮不修改模型、TileSight 或上游 kernel，先扩充中央测例表，再运行新批次。

固定 TileOps 版本为 `ec7637d9bc886aceb861a4c99782ac9b42c614cf`。完整源码清单包含 183 个 manifest Op、243 个 Kernel 类声明（包括基类）、228 个 Op/kernel 关联。这三个分母不同，不能将类声明数当作可执行测例数。

当前新增后有 43 个显式测例，关联 36 个 Kernel 类声明：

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

独立审阅已通过（CODE PASS），30 项工具合同测试通过。审阅核对了 26 个原始 unary 函数以及其余 12 个新增 factory/JIT 签名、输入和输出位置；真实构建与执行仍需本批次确认。GeluTanh 作为 GeluFwdOp 的显式额外 leaf 登记，但 manifest 没有对应的精确 kernel_map 关联；不将其声称为默认分派覆盖。

本批次暂未执行，不能由清单验证推导端到端成功。后续在本文件补充实际版本、路径、统计和问题；扫描期间不修模型或 kernel。
