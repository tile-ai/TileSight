# R3 私有标量排除验证

2026-09-21。设计及限定代码审阅已独立通过，产品修改已实施；共用四代表回归结果见 [R3集成验证](middle-device-r3-integration-validation-20260921-cn.md)。未提交、未推送。

修改只新增 `SourceAccessProofs._private_for_exclusion`，由 private_exclusion 调用。原 local 行为保留；新增 scalar_state 必须 local_allocation、有非空字符串 storage_identity 且没有其他同存储 view。原 `_private` 不改，reaching-store 不新增 scalar_state 支持。

## 测试与原始记录

- 本地私有标量与既有依赖闭合测试末版：45 passed、1 TileLang 依赖跳过，1.14秒。
- 183 独立 CPU checkout `/home/ang.gao/r3-dependency-20260921-gm3eBN`：首轮44 passed，补审阅建议两反例后 **46 passed，2.99 秒**。包括真实 `T.alloc_var` 提取、同臂、缺来源、别名、循环变化/数据读取谓词、仅修改scope后reaching-store不扩张等测试。XML：`r3-private-scalar-tests.xml`。两轮不相加。
- 真实提取测试最初手工使用了错误的 AllocBuffer 构造方式，随后缺少 Block 分配来源；已改成正常 `T.prim_func/T.Kernel/T.alloc_var` builder，不修改提取器、不补造来源字段，最终通过。
- 全程 CUDA_VISIBLE_DEVICES 为空；未运行 GPU、NVCC、NCU、CUPTI。

## FP8 indexer 原始事实重放

对 R1 保存的同一 bundle，分别使用 R1 原代码与本次修复重算 dependency projection：

| 项目 | 修复前 | 修复后 |
|---|---:|---:|
| 已有正式依赖边 | 21 | 21，逐字段精确相同 |
| 未定顺序诊断 | 1（22 对访问） | 0 |

原语义事实、操作、访问、工作量表达式均未修改。22 对排除均有同一线程私有存储及不变条件相反分支证明，不是删除已存在的依赖边。

远端记录：`r3-fp8-projection-before.json`、`r3-fp8-projection-after.json`；只读诊断脚本 `probe_saved_dependency_projection.py` 保存完整边及输入 SHA。脚本位于独立 copy-origin 实验 checkout，未作为正式产品入口。

## 正式入口的下一项阻断

使用 `tools/scan_middle_ir.py --case fp8-lightning-indexer --workers 1 --timeout 120` 重新从原始源码分析。现已越过此前语义依赖阻断，但在 `values_work` 报 `cannot determine required workload count`。记录在 `r3-fp8-formal/fp8-lightning-indexer/result.json`。

因此，本次只关闭私有标量依赖误判，**尚未恢复该测例的完整 latency**。正式失败耗时5.45秒，含进程启动6.07秒。保存bundle配合原case input_values重复求值，定位为 region:0020 / expr:0067（由两个私有状态读组成的ceildiv工作次数），required_inputs为空，SOURCE_VALUE_UNSUPPORTED；不是据此认定用户缺少输入。输入数据与循环状态求值需另行定位和审阅，不在此次修复中继续补丁。
