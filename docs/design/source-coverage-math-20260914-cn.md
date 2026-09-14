# 基础数学调用补齐方案

状态：设计审阅通过后实施，22项完整预测和115项测试通过，最终[独立代码审阅通过](../validation/source-coverage-math-code-review-20260914-cn.md)。基线 `039d86a`，分支 `fix/source-coverage-math-20260914`。这是全仓修复计划 B 的数学调用部分；shuffle 和两个依赖问题另行处理。

## 1. 原始证据

从101固定 TileOps `7435f741` 的冻结记录恢复22个 builder，用原 config 调用 get_tir；22/22 TIR SHA256 与原失败输入相同。恢复只使用保存的构造字段及原 `_build_kernel`，不调用 init_config/编译/forward，不需 GPU。诊断脚本在仓库外，不成为产品分支。

下表 identity 来自真实 Call.op.name，不按 TIR 打印出的 Python 函数名称猜测。

| Call identity | 测例 | 原样保留的语义 | 输入/结果 | 工作量类别与官方引擎 |
|---|---:|---|---|---|
| `tirx.call_extern` + 精确 callee `__fdividef` | 2 | 快速浮点除法，不等同精确除法 | 2个FP32→FP32 | arithmetic / cuda |
| `tl.max_nan`, `tl.min_nan` | 10 | 保留NaN传播操作身份，不改写为普通max/min | 2个同型浮点→同型；FP16/BF16/FP32 | compare / cuda |
| `tirx.copysign` | 与后两项合计4 | 复制符号，保留符号零语义 | 2个FP32→FP32 | arithmetic / cuda |
| `tirx.round` | 同上 | 保留round身份，不改成nearbyint/trunc | 1个FP32→FP32 | conversion / cuda |
| `tirx.fmod` | 同上 | 浮点余数，不等同floor modulo | 2个FP32→FP32 | arithmetic / cuda |
| `tl.__log` | 4 | 保留快速对数身份 | 1个FP32→FP32 | sfu / sfu |
| `tirx.log1p` | 2 | 保留log1p，不改写为log(1+x) | 1个FP32→FP32 | sfu / sfu |

Pow的表达式已在高层TIR展开，不能额外再算一个pow；只补上其中缺失的三种调用。`copysign` 包含字母 `cos`，当前按子串检测SFU的逻辑会误判它，故新调用必须使用明确类别，不能只扩大名称名单。

## 2. 接入方式与边界

建立一个小型集中数学规则表：精确operator/callee、参数数目、输入/结果dtype限制、唯一语义opcode、effect、work category、语义说明。由它生成现有CallSurface注册，不能另外手写第二份名单。

提取器在处理这些Call时验证上述签名；表达式与Call事实必须使用同一判断。错参数数目、错dtype和未知extern仍是unknown/opaque。规则只覆盖上表，不能因名称像log、cos而信任新的extern。正常参数表达式、原始Call身份、operand关系和source来源仍保留。

工作量直方图对这些已注册opcode从同一规则表读取category，然后沿用已有operation-local纯表达式去重、逻辑元素数与外层执行次数。原有非本组操作分类不在本次大范围重写。不得改kernel分类、值绑定或依赖顺序以制造通过。

送给官方 `ScalarWorkSpec` 的 `op_class` 保留唯一语义opcode，count=每元素调用数×逻辑元素数，沿用当前正式路径一项操作对应一个issue-equivalent的约定。`bind_work_throughputs` 使用 H200 官方 `arch.*` 数据；不新增系数、定标包或 explicit_capacity。官方 `48e4158` 的 throughput.py按engine/dtype选capacity，常规路径不按op_class单独校准。

**成本含义必须披露**：上述是架构吞吐近似，不是精确的除法/余数/舍入/NaN操作微指令耗时。该近似作为工作量证据写明，并传到官方ScalarWorkSpec.attrs/已有cost说明中；SFU继续明确使用官方dtype_agnostic_sfu fallback，BF16继续使用现有声明的dtype别名。保留函数语义不意味着本工具执行数值求值；若函数结果影响工作量且现有value evaluator不能求值，仍按既有明确输入/失败协议报告，不能默认常量。

## 3. 验证

1. 每条规则的identity、合法签名、NaN/round/log1p独立身份测试；错误callee/参数/dtype拒绝，copysign明确不是SFU。JSON往返后opcode/category/参数关系不丢失。
2. 真实高层TIR→语义→Work→官方ScalarWorkSpec/binding测试。查一项工作量计一次，Pow不额外算整项，count、dtype、engine及官方capacity来源可追溯。仍不能精确求值的数据不假装已求值。
3. 重放22个冻结输入并逐项保存config、TIR SHA、状态、原始与新call清单、Work、官方绑定及完整时间。不只改semantic_complete旗标。若仍有下游缺口，单独记录，不按名称豁免；不把22个测例写成22类kernel。
4. 定向回归上一轮collective、有效访问范围、表达式复用与计数；重放公开GEMM/GQA/Sum/GELU配置，比较结构、Work和预测。纯追加调用注册会改变全局catalog身份摘要，须明确区分这种变化与业务字段变化。
5. 完成后独立代码审阅。此轮不执行全仓CUPTI，不修改官方性能数据；不宣称恢复latency等于达到误差门槛。

## 4. 后续

`tl.shfl_down_sync`、`tl.shfl_sync` 要保留mask/value/源lane/width，以及跨lane读值关系。真实样例含条件写v_new后shuffle广播，不能仅作为普通纯标量函数合入本组。先核对依赖表，再单独设计；C组BMM FP8与TopK依赖问题也不夹带本次修改。
