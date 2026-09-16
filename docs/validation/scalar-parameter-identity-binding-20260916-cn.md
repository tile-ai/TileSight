# 参数身份绑定修复验证（2026-09-16）

状态：设计、实现和最终验证完成，独立代码审阅及结果报告验收均已通过。

设计：[外部标量参数身份绑定](../design/scalar-parameter-identity-binding-20260916-cn.md)。
基线 `37c7075`；固定 TileOps `ec7637d9bc886aceb861a4c99782ac9b42c614cf`、
TileLang `2d63708c8ad57196051c4636a1167c5453c73a48`、
TileSight `48e4158459bee5df830ae4ab7dda541edaa3dc4d`。

## 修改范围

- 新增显式 scalar 输入描述，以原 PrimFunc 参数位置和 dtype 绑定；名称仍可用于无歧义的旧输入。
- 保留身份记录并用于工作量求值、分支参与数、copy 有效范围、JSON 保存后的重建。
- runtime_arguments 增加位置载体，同名参数即使值相同也不合并。
- 固定测例与运行参数组装采用相同描述；只更新 MHC Pre 和两个 MHA Decode 测例的输入表示，数值和 kernel 源码不变。
- 不涉及 GatedDeltaNet，不改变 TileSight cost、依赖/调度策略，不执行 kernel、nvcc、CUPTI 或 NCU。

## 独立审阅

设计审阅要求补齐 copy 查询回放和 runtime ABI，已补入并得到 DESIGN PASS。
实现审阅发现描述标签仍可被名称路径误用，以及 scalar 与 shape 重名时 runtime 名称投影有歧义；
修正后增加对应反例与公共 API 测试，得到 CODE REVIEW PASS。最终结果报告经独立核对测试 XML、
三例绑定记录、七例模型结果及四例基线对照后，得到最终验收 PASS。

## 合同测试

183 上设置 `CUDA_VISIBLE_DEVICES=-1`，使用 `tilesight-tl012` 环境及固定 TileSight checkout。
15 个相关测试文件共 **224 passed、1 deselected**，无依赖跳过。
包含三个固定上游测例的真实 get_tir、位置绑定及不执行 kernel 的运行参数组装测试。

单独排除的 `test_r1_candidate_is_deterministic_and_split_aware` 在未修改基线中同样失败：
历史 manifest 的文件摘要/长度与登记不一致，涉及 `tileops-kernel-dispatch-reconciliation-stage7.json`
和 `tileops-kernel-specialization-matrix-stage7.json`。本轮没有更新这些文件或改写预期摘要，
该问题不是本轮回归，也没有算成测试通过。其余两个旧 copy 单元测试只更新 mock 的入口名，断言不变。

## 三例绑定与后续边界

| 测例 | 绑定及运行参数组装 | 工作量投影 |
|---|---|---|
| mhc-pre | 通过：alpha 参数位置 5/6/7，repeat 11，eps 12 | 通过 |
| unmapped-mha-decode-nosplit-8192 | 通过：seqlen 参数位置 3，值 8192 | 通过 |
| unmapped-mha-decode-split-8192 | 通过：位置 3；split_length 保持位置 6 的 tensor 输入 | 原入口错误消失，后续工作量求值失败 |

分片 MHA 的新错误为 `SOURCE_VALUE_UNSUPPORTED`，表达式 `expr:0020`，区域 `region:0019`，
`required_inputs=[]`。当前提供的输入已绑定，不应继续归类为缺少名称映射；
应后续沿表达式、读写和循环状态排查，本轮不放宽检查。

## 最终正式模型结果

以下结果全部来自最终实现的正式文件入口，经固定工具 `batch --model-only` 生成。
单位为微秒，未采集实际执行时间，不据此宣称预测准确率。

| 测例 | 模型状态 | kernel-body latency（µs） | 对照 |
|---|---|---:|---|
| mhc-pre | complete | 2.279269 | 本轮新增完整输出 |
| unmapped-mha-decode-nosplit-8192 | complete | 192.035022 | 本轮新增完整输出 |
| unmapped-mha-decode-split-8192 | 未完成 | — | 已通过绑定，仍为上述工作量求值错误 |
| gemm-ws-f16-8192 | complete | 2191.467054 | semantic_summary 与完整 results 均与前轮严格相等 |
| gqa-ws-f16-s8192-h16-kv4-d128 | complete | 817.974222 | 同上 |
| sum-simple-f16-8192x8192 | complete | 36.049200 | 同上 |
| gelu-regcopy-bf16-67108864 | complete | 71.231390 | 同上 |

对照来自前轮 `source-json-boundary-results-20260916/`，不是新设预期值；
比较的是完整结果对象，不只是四舍五入后的表格数值。

以[前轮 236/272 累计结果](tileops-remaining-latency-20260916-cn.md)为基础，新增两项后为
**238/272 已有完整模型 latency，34 项尚未完成**。这是历史全仓结果加定向验证的合并统计，
不是本轮重扫 272 项。三个入口参数绑定问题全部解除，但不等于新增三个完整 latency。

## 重现方式

在固定环境设置 `CUDA_VISIBLE_DEVICES=-1`、`PYTHONPATH=src:.:runtime/src` 和固定
`TILESIGHT_SOURCE_ROOT`。模型命令为 `python -m tools.tileops_cases.batch --model-only`，
以 `--case` 分别传入上表七项，`--output` 使用新目录，`--tilesight-source-root` 使用固定官方 checkout。

合同测试文件为：`test_scalar_parameter_identity.py`、`test_workload_values.py`、
`test_source_entry_json_boundary.py`、`test_tileops_fixture_values.py`、`test_tileops_source_entry_values.py`、
`test_source_binding_work.py`、`test_source_pipeline_quantity_context.py`、`test_copy_valid_region.py`、
`test_source_work_counts.py`、`test_atomic_execution_counts.py`、`test_source_tile_atomic.py`、
`test_source_pipeline_cost_entry.py`、`test_user_entry_contracts.py`、`test_tileops_entry_provider_r1.py`、
`test_tileops_entry_provider_v2.py`，均位于 `tests/`。仅通过
`-k 'not test_r1_candidate_is_deterministic_and_split_aware'` 排除上述独立复现的历史失败。

## 原始证据

183 隔离目录 `/home/ang.gao/scalar-identity-20260916-yZdEvM/`：

- `tests-final.xml`：224 项通过的测试结果。
- `binding-audit.json`：三例位置、dtype、值、运行 ABI 检查及工作量错误。
- `final-results/`：最终代码的七例正式模型入口结果。
- `results/`：中间版本结果，仅用于审计，不作最终验收。

本地副本在仓库外 `../scalar-identity-results-20260916/`；完整中间数据不加入产品仓库。
该目录的 `baseline-manifest-reproduction.txt` 为本轮基线复现命令、退出码及工具输出的转存，
明确标为 transcript，不作为新增测试运行计数。

`batch --model-only` 复用工具中的 `ncu prepare` 命令名，但没有调用 NCU 程序；
采集、编译、联合重算和 CUPTI 均为 `not_run`。结果不表示实测准确率达标。
