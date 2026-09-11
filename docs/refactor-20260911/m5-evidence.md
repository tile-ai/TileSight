# M5：工具职责与 runtime 合同

当前状态：实施、定向验证与[独立审阅](review-m5.md)全部PASS，随M5阶段本地提交保存。独立审阅重跑110 tests/18subtests、另24生产来源测试及8oracle，均通过。

## 实施范围

九个工具实现按 `tools/cases`、`scan`、`capture`、`compare` 迁移；旧启动文件保留，导入为同模块引用，执行转到新实现。仓库根定位修正一层；CUPTI子进程仍调用原稳定worker路径。pytest插件保留原bare加载名，防止配置落在另一份模块状态。测例规则、输入recipe和8K筛选均未改变。

原 `tileops_cupti_validation.py` 的13个身份函数移到 `contracts/identity/workload.py`，v2/v3字段与摘要算法保持原样。两个纯记录移到 `contracts/runtime/cupti.py`、`contracts/comparison.py`；4个已有报告比较函数移到 `report/comparison.py`。19个定义AST完全相同，解析器仍在tools，报告/合同不调用采集工具。

Stage-F来源清单替换已删除contracts.py并增加其拆分定义和语义实现；direct-store v4.1的producer清单绑定真正的model/contracts文件和拆分依赖。原七个执行模块的import/file校验通过；未修改历史manifest或任何现存实验产物。新的来源清单只能用于新的冻结，不能冒充旧扫描来源。

runtime新合同/Protocol/not_run占位和表格适配见[m5-runtime-evidence.md](m5-runtime-evidence.md)。报告只为新runtime schema增加分派，HTML使用独立实测文案并复用转义表格、CSS及文件发布；原模型5份输出必须保持字节不变。

## 已完成验证

```text
tests/test_refactor_tool_boundaries.py + test_tileops_cupti_validation.py + test_large_tileops_bridge.py
81 passed（19新边界 + 62既有工具测试）

tests/test_h200_direct_store_v4_1_inventory.py
24 passed, 1 historical failure（见下）

tests/test_refactor_runtime_contracts.py
12 passed, 18 subtests passed（含公共HTML/CSV发布）

tools/refactor/check_baseline.py
8组原有oracle全部PASS；不重复无关大图
```

新边界包括9个新旧模块身份、pytest捕获状态、6个从临时工作目录启动的旧命令--help、19定义AST、当前producer文件可定位、固定NCU四文件冻结内容。未启动GPU、扫描、nsys或远端操作。

runtime最终补测前曾合跑工具、runtime与报告7文件为117 passed/16 subtests；之后新增公共发布用例和UUID反例，最终runtime限定12 passed/18 subtests如上。不同集合有重叠，不相加宣传覆盖数量。原5报告的冷进程字节gate通过；所有fixtures与固定NCU目录相对HEAD无diff。

## 明确保留的历史失败

M5修改前，三个预检文件合跑为68 passed、5 subtests passed、20 failures（含subtests）；全部失败属于Stage-F旧registry快照先行拒绝，错误为 `Stage-F call registry snapshot drifted`。随后只用一个代表测试，在2357b769 Git内存生产实现重跑：同一错误，1 failed/16 deselected（7.96s）。不再重复整组历史失败。

direct-store v4.1的 `test_saved_domain_diagnostic_is_reproducible` 报 `formal P3 analyzer source differs from frozen evidence`。涉及的 `analyze_h200_transfer_p3_v4_domain_diagnostic.py` 和 `analyze_h200_transfer_formal_p3_v4.py` 相对2357b769均无差异；该门槛核对历史producer摘要，不通过不意味着本次改变成本数值。其余24项通过。没有刷新历史摘要或放宽该校验。

主目录、远端、NCU部署和GELU/CTA实验分支均未操作。
