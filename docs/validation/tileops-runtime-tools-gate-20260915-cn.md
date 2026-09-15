# TileOps runtime 批次工具定向验证

本轮只固化测试工具，不改模型、runtime 产品代码或上游 kernel。设计见[实施计划](../design/tileops-runtime-scan-tools-20260915-cn.md)，用法见[套件说明](../../tools/tileops_cases/README.md)。全仓扫描是发布后的下一步，本记录不是全仓覆盖或精度验收。

## 已通过的接口

- 全仓静态 inventory：183 个 manifest Op、243 个 Kernel 继承类声明（包括基类）、228 条 Op→kernel 关联。当前中心表仅有 5 个 case；未映射条目明确记为缺少 fixture 或来源关系待确认。
- 定向 CPU 合同：28/28 通过；新增工具 Ruff F 检查通过。
- 固化后的 GELU 真实 source/model、编译、NCU 独立报告、联合反馈及 CUPTI 分别完成。
- 代码和真实结果经过独立审阅，最终结论 CODE PASS，可发布接口。默认 NCU application replay/cache-control=none；设备条件失败或超时停止批次并保留前序成功阶段。失败分类不解析日志文本。

## GELU 参数与环境

Case 为 `gelu-regcopy-bf16-67108864`，对应 TileOps `GeluFwdKernel` 原 BF16 函数体与 `_make_unary_regcopy`；N=67108864、threads=128、npt=16。输入是 CPU seed=4001 生成的 normal 配方，shape `[67108864]`、stride `[1]`、offset=0；原 JIT 输出位置 `[1]`，实际编译 sm_90a。

设备为 183 的 H200 GPU1，UUID `GPU-3a3112ff-837c-3b87-38d1-cb203d656589`，132 SM，SM/memory 频率 1500/3201 MHz，driver 595.71.05、Torch 2.10.0+cu129、TileLang 0.1.12。TileOps 固定 `ec7637d9bc886aceb861a4c99782ac9b42c614cf`，官方 TileSight 固定 `48e4158459bee5df830ae4ab7dda541edaa3dc4d`。

| 项目 | 数字或结论 |
|---|---:|
| 纯模型 kernel-body latency | 71.231390476 µs |
| 联合模型 kernel-body latency | 71.212233780 µs |
| CUPTI 中位数（20 launches） | 84.559500 µs |
| CUPTI 均值 | 84.461800 µs |
| 纯模型相对 CUPTI 中位数误差 | -15.761812% |
| 实际符号与 launch | main_kernel，grid=32768×1×1，block=128×1×1 |

联合反馈实际采用执行条件与访存量。四类访存量分配守恒，同一资源 owner 未重复添加，报告中的 memory digest 与 native 实际消费值一致。NCU 状态 partial 是缺失指标透明保留，不代表采集失败；异常计数仍由现有 runtime 拒绝，不由工具修正。

该例未达到 10% 精度分界，本轮不调整模型追求对齐。NCU 使用 application replay、cache-control=none、5 次预热、一次目标采集；CUPTI 使用相同数据配方的独立地址副本、5 次预热、20 次 kernel Activity。两者缓存/地址条件分别记录，不宣称完全相同。

## 失败与修复、证据版本

NCU/联合数据来自工具提交 `7dd5517`。首次 CUPTI 拒绝设备身份：Torch 返回 UUID 不含 `GPU-` 前缀，而 nvidia-smi 与请求含该前缀。这是工具格式转换问题；提交 `8a84950` 与既有 NCU 逻辑统一规范化，并补充 CPU 测试和单独设备条件错误边界。

随后只重新准备源层 baseline 并补 CUPTI，没有重复采 NCU。`baseline-check.json` 明确验证修复前后预测时间精确相同、TIR SHA 相同：`f16846804d13d11fa1558a4c507a7246010ae7165c8aa3cc1732a0b2cad6a87b`。两份采集对应不同工具提交，不能冒充一次运行；模型/kernel/输入配置未变。

原始远端目录：`/home/ang.gao/tileops-runtime-tools-gate-20260915-huXs0Pjz/`。

- NCU/联合：`results/gelu-regcopy-bf16-67108864/model/`，joint.json SHA256 `a9ab6053258b5bc9cd1fb97d8a2e6f338272b355441ecbb9387546fc8078e4f8`。
- CUPTI：`cupti-fix/`，comparison.json SHA256 `3b33a76efba2693fbed90d6b35c0f261094e5b56a93ad71515615f89f9306aa9`。
- 补验 baseline：`cupti-fix-model/`。
- 本地副本：`C:/Users/AG/新建文件夹/tileops-runtime-gate-evidence-20260915/`。

原始 CSV、NSYS/NCU 报告、receipt、manifest、输入与环境记录均保留，未加入源码仓库。
