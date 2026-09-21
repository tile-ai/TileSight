# Manifest 中央合同整理：验证记录

日期：2026-09-21。基线 `fe5630959b1709dcad626c25d211b08c81f2b731`，本轮不 commit/push。范围见[方案](../plans/manifest-contract-consolidation-plan-20260921-cn.md)，独立审阅见[代码审阅](../plans/manifest-contract-consolidation-code-review-20260921-cn.md)。后续失败分类/census 方案不是本轮产品修改。

## 实现与边界

中央纯合同持有 AnalysisRequest、SourceManifest、RuntimeRecord 与唯一 V4 codec/身份投影；model PreparedAnalysis 持有同次 capture/原始及准备后完整逻辑结果，唯一生产快照。runtime 不再拼伪 profile 或实现另一套 source identity；driver 沿同一 prepared 取外部绑定，不把整个 factory 配置当 runtime scalar。

有效编译配置与来源说明分离。scalar/shape 用唯一外部 identity、IR ABI dtype、值表示；原参数名、descriptor label 和声明渠道完整保留，但不重复成为有效输入身份。显式输入冲突、ABI 类型错误、被替换或删掉请求的 prepared 拒绝。V1/V2/V3 保留离线解码/比较/报告；新 receipt、观测输入选择和 joint 均限 V4，不补 hash 升级旧记录。

中间 IR 逻辑、device kernel 级执行环境、逐字段 fallback、R2a、DAG/model_native 与成本策略均保留；没有新增 copy 来源关联、同步、Program 迁移、持久缓存或 sandbox。真实 GPU/NCU/joint 端到端仍未验收。

## 测试证据

本地原始 XML 位于 `C:/Users/AG/AppData/Local/Temp/`：

| 验证 | 结果 | 证据 |
| --- | --- | --- |
| 首轮中央合同及调用方 | 132 passed / 20 skipped | manifest-contracts-first.xml |
| 扩展 runtime/refactor 边界 | 119 passed / 18 subtests | 终端结果，37.44 秒 |
| 修正 legacy、严格类型、输入一致性 | 58 passed | 终端结果，1.38 秒 |
| 最后本地 `pytest tests` 全套 | 1512 passed / 256 skipped / 280 subtests，315.72 秒 | manifest-contracts-full-tests.xml |
| 最后入口/纯合同定向 | 39 passed / 13 skipped | 终端结果，1.18 秒 |

首次误用无目录限定的 `pytest`，收集到了 `tools/fixtures` 中需要 torch 的外部示例，7 个收集错误；没有运行 GPU。随即使用既有测试目录 `pytest tests`，以上全套数字不隐去这次收集失败。

远端独立目录 `tileops-dev:/home/ang.gao/manifest-contracts-20260921-uwSfkN`：

- `manifest-targeted-first.xml`：82 passed / 42.71 秒，真实 CPU lowering、中央合同与既有 scalar identity；已复制到本地 Temp 同名文件。
- `manifest-prepared-closed.xml`：27 passed / 8.22 秒，修正后的真实 prepared 全模块；已复制到本地 Temp 同名文件。包括五种同值输入声明身份正例、factory-only 不绑定内部轴、live/runtime 与请求变更拒绝、input_values/value_analysis.inputs/binding_sources/request=None 篡改反例、显式 int32 错类型/越界拒绝。
- 中间曾有新测试消息 regex 不匹配、补兼容行时局部变量遮蔽 source_identity 的失败，未更改成本期望；最终 27 项已覆盖修正。

本地全套启动后最后两处 model 小修正是“删除 request 不能绕过验证”和“旧命名 scalar row 的 parameter_index 兼容投影”；由最新远端 27 项覆盖。本地缺 TileLang 的相关测试跳过不算实际编译证明。

环境：Python `/home/ang.gao/tilesight-source-venv-final-gvyoKK/bin/python`；`TILESIGHT_SOURCE_ROOT=/home/ang.gao/tilesight-preview-20260920-r29R3c/upstream`，revision `7dd2179f0e8f89039cd1296b184750cde759fa5d`；TileLang v0.1.12；`CUDA_VISIBLE_DEVICES=`、`V2P_NUM_SMS=132`、`PYTHONDONTWRITEBYTECODE=1`、`PYTHONPATH=src:.:runtime/src`。无 NCU/GPU 全仓重采，无已知四个早编译 builder 重跑。

收尾逐文件比较本地与远端全部 23 个本轮新增/修改 Python 文件的 SHA256，0 个差异；`git diff --check` 通过（只有既有 Windows CRLF 提示）。

## 同配置四例

本轮新产物 `manifest-fixed-representatives/`，基线 `/home/ang.gao/device-context-20260921-JWu6ay/formal-fixed-representatives/`。不是不同形状的 examples 冒充同配置比较。

| case | 本轮延迟（微秒） | 与基线 |
| --- | ---: | --- |
| gemm-ws-f16-8192 | 2356.0859203220186 | 精确相等 |
| gqa-ws-f16-s8192-h16-kv4-d128 | 856.0179174004867 | 精确相等 |
| gelu-regcopy-bf16-67108864 | 71.23139047619047 | 精确相等 |
| sum-simple-f16-8192x8192 | 36.04919999999999 | 精确相等 |

4/4 complete，compute/access partial 均 0；每例 source/middle/normalized/host/device 完整 IR 内容精确相同。`representative-comparison.json` 保存全 profile 的差异字段分类，`compare_representatives.py` 保存只读比较脚本（均在远端新目录，本地 Temp 有 comparison JSON）。

完整 bundle/profile **不是字节相同**：新增 `compiled_execution.analysis_request`、真实 capture 耗时，以及既有跨进程 stable_id 和派生 semantic/bundle/model/projection/schedule digest、operation_signature。逐叶对比没有其他工作量、结构、访问、成本或延迟数值改变；不将这些跨进程标识替换为近似身份，也不据此复用持久化模型图。NCU 原始观测关联与派生模型图身份仍是不同边界。

## 双 wheel 与部署

根包/runtime 同为 0.4.0；runtime 普通依赖精确 `tilesight-for-tilelang==0.4.0`，joint extra 保留空兼容名。两包实际构建并在新的临时 venv 用 `--no-index --find-links` 安装 runtime，自动取得同版本根包。`pip check` 输出 `No broken requirements found.`；隔离冷导入 AnalysisRequest/codec/runtime CLI/report 后确认未载入 model、TileLang、TVM、torch、TileSight。

产物与新 venv：`C:/Users/AG/AppData/Local/Temp/manifest-wheel-20260921/{wheels,venv}`。末版根包已重新构建以纳入最后 model 补丁：

- root wheel SHA256：`0f581c2e2e1d6b9fde84bd8d8cfe471fc2f43d9fd8e12a492f183c2619eaa410`。
- runtime wheel SHA256：`7722779b3d21db30ac44a0a5da6bfbd02395d9f8d4cf2d57b16a7197190ae753`。

该检查证明打包依赖与纯导入边界，不代表真实 joint 完成。独立终审结论以审阅文档为准；本轮没有发布包、提交或推送。
