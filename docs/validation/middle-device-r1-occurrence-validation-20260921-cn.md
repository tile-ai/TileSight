# R1 occurrence 索引定向实施与验证

日期：2026-09-21。对应 [限定设计审阅](../plans/middle-device-failure-remediation-design-review-20260921-cn.md) 的 R1；本记录不代替独立代码审阅、14 个 F03 阶段验收或四代表完整回归。

## 实施范围与身份

修改 `model/frontend/census.py`、`semantic.py`、`model/semantics/extract.py`，新增内部 `model/frontend/occurrence.py` 与 `tests/test_occurrence_index.py`。未修改 manifest 合同、版本、R4 resolver 或语义调用注册表；保留接收时已有未提交改动。无 commit/push。

前端构建一份 OccurrenceIndex，交给 census/extractor。所有 FFI 登记的 typed visitor 方法统一包装，原 TVM visitor 继续枚举子节点，语义 handler 仅执行一次。语句位置由父语句内子语句序号组成，语义访问时按位置与 `same_as` 双重核对，完全删除按节点类型的剩余队列。循环 body 只记录一个结构位置。

表达式对象使用 hash 桶并逐项 `same_as`，没有 handle 或 Python id 回退。索引保存对象与有序直接引用边，不展开共享子图。语义表达式/调用仍按实际使用解释；现有 FactSource.details 保存 statement_occurrence_id、expression_use 和 expression_object，明确区分 value/index、调用参数槽、控制 token、分支条件及元数据根。同一对象在重绑定前后不缓存语义结果，不合并访存或副作用。

保留现有局部结构 stable anchor 算法；新增结构路径不直接替代 stable_id。提取器现有 producer_version / FactSource.extractor_version 从 `1` 改为 `2`。新的 source_index、语义及派生摘要应重新产生；V4 manifest 版本不变。原始 IR、编译配置与有效输入不变，原始观测是否可复用仍由中央 identity_view 与记录版本决定。旧派生图不得凭旧位置附着到新图，既有 payload conservation 检查保留。

旧语义表达式算法会展开共享表达式。此次不引入 CSE，而是在紧凑索引上逐语句计算饱和的表达式使用计数：单语句超过 10000 次时明确拒绝。计数不包含子语句边、循环次数或整个 kernel 的节点数；这不声称支持任意巨大 DAG。10001 个小语句通过该预检。未新增未知调用语义，也未扩大对既有未支持表达式类型的解释范围。

产品冻结 SHA256：

| 文件（相对 src/tilesight_for_tilelang） | SHA256 |
|---|---|
| model/frontend/occurrence.py | `1bc0ded1a1d41084d2e439db32f83bdc63710f32c02f1814217935ed4088772a` |
| model/frontend/census.py | `6d378d4d13c545dac063f55befc566d357110cc9e34c313b2cdc38f27d0e927d` |
| model/frontend/semantic.py | `f8fb36780254a5a6f6183a02e32ae1d9b013c01cd4958b0f2c3f80f8a73a2a39` |
| model/semantics/extract.py | `dd54494c9088eaed3b4bd3c8a1e2fa7a8e3c711ecdd67c0cb145c13048d48516` |

## 定向测试

远端独立目录：`tileops-dev:/home/ang.gao/r1-occurrence-20260921-fRF8zO`。
Python：`/home/ang.gao/tilesight-source-venv-final-gvyoKK/bin/python`。
环境：`PYTHONPATH=src:.:runtime/src CUDA_VISIBLE_DEVICES='' V2P_NUM_SMS=132 PYTHONDONTWRITEBYTECODE=1`。均为 CPU IR/语义测试，无 codegen、NVCC 或 GPU 执行。

第一组最终执行：

```text
python -m pytest -q \
 tests/test_occurrence_index.py tests/test_vnext_phase1_semantic.py \
 tests/test_dag_lowering_stage1_semantics.py tests/test_semantic_values.py \
 tests/test_semantic_order.py tests/test_call_semantics_stageb.py \
 tests/test_source_math_calls.py tests/test_source_shuffle_calls.py \
 tests/test_compute_expression_graph.py tests/test_refactor_semantics_boundaries.py \
 --disable-warnings --maxfail=3
```

结果：**133 passed / 13 skipped / 2 subtests passed，13.31 秒**。原始日志 `r1-unit-results.txt`。保留并通过了已有 shared Call / 不同 BufferStore wrapper 回归、无关前置兄弟不改变 stable_id 回归与 payload conservation 篡改拒绝。

独立审阅建议补充两例后，仅重跑新增测试文件：**17 passed / 2 subtests passed，7.38 秒**。原始日志 `r1-occurrence-final.txt`。两组并非互不重叠，不能相加冒充不同测例总数。

新增测试覆盖：同一 Evaluate/BufferStore 两次出现、两个独立但内容相同的语句、分支各自引用共享语句、128 次循环不展开、SBlockRealize/SBlock/For/SeqStmt typed hook、跨 wrapper 对象同一性、人工 hash 碰撞、嵌套同类 Call、重复参数槽、相同 BufferLoad 位于 value/index、重复副作用调用、顺序重绑定与分支绑定恢复、registered_control 的重复 token 槽、错误嵌套 call payload 拒绝、完整 bundle JSON 往返与两个独立冷进程的新位置/有效事实比较。

共享 DAG 压力：40 层 `Add(x,x)`，索引精确为 41 个表达式对象、81 条直接引用，测试要求索引构建少于 5 秒并验证表达式展开明确拒绝。大型平坦 kernel 反例包含 10001 个 Evaluate，计数预检正常通过。

冷进程比较去除旧 stable_id 后逐字段比较 census、operations、expressions、calls、accesses、controls、variable_definitions。它验证本次新增路径、使用归属及最小例的有效内容；不是对所有真实 kernel 的全量跨进程 stable_id 承诺。既有跨进程 stable_id 波动按设计单列，不在本轮重构。

## 验证过程中的环境与测试修正

初次同步缺少 experiments、docs/manifests，Stage1 夹具测试报文件缺失；补齐后 28 项全部通过。新增冷进程测试最初未转换 FrozenJsonMap，修正测试序列化后通过。

独立审阅建议新增控制 token 测试时，首次构造了参数不符合 TileLang printer 假设的 mbarrier intrinsic，触发 TVM script printer segfault。该无效测试已替换为测试范围内临时注册的 extern control surface，验证真实 registered_control 提取分支并在结束后恢复注册表。最终 17 项通过；无产品 registry 修改，无 GPU/codegen。原故障不被当作产品 R1 回退或已支持任意 mbarrier 参数的证据。

## 后续共享验收

主 session 负责冻结产品版本后的 14 个 F03 capture+semantic 回放，以及 GEMM/GQA/GELU/Sum 四代表正式流水/latency 回归；本实施 session 不重复运行。14 例原节点清单异常消失只算该阶段验收，后续缺口另列，不能宣称端到端完整。全套产品测试与最终独立代码审阅另行记录。

## 主 session 集中验收结果

2026-09-21 补充：本组产品四文件保持上述 SHA，另合入已单独审阅的 R4 resolver。远端 `r1-semantic-replay/code-identity.json` 的全部346个 src 文件与本地逐文件SHA一致。

### 原节点清单失败测例

14个F03均已走过原失败的 capture+semantic 阶段：13个 assessment complete，`fp8-lightning-indexer` 的图可以建立，但仍是 `unresolved_dependency_order`。没有运行这14例的完整成本/latency，因此不将其写为14个新增端到端成功项。

| case | 图评估 | 分析耗时（秒，不含独立进程启动） |
|---|---|---:|
| attention-nsa-selected-s8192-h16-d128 | complete | 17.75 |
| attention-nsa-topk-s8192-h16-d128 | complete | 25.50 |
| deltanet-bwd-carry-s8192 | complete | 11.50 |
| deltanet-fwd-state-s8192 | complete | 9.63 |
| fp8-lightning-indexer | partial，依赖未定 | 4.88 |
| gdn-dh-recurrence-bwd-tl-s8192 | complete | 31.76 |
| gdn-h-recurrence-tl-s8192 | complete | 14.20 |
| gdn-prefill-dense-group-start-scan-bthd-tl-s8192 | complete | 6.08 |
| gdn-prefill-group-transition-summary-bthd-tl-s8192 | complete | 10.34 |
| gdn-prefill-grouped-replay-bthd-tl-s8192 | complete | 11.22 |
| gdn-prefill-h-recurrence-bthd-tl-s8192 | complete | 12.41 |
| gla-fwd-state-s8192 | complete | 6.48 |
| mamba-chunk-state | complete | 4.54 |
| unmapped-gqa-general-prefill-8192 | complete | 9.74 |

同一批额外重建了4例供后续调查：MLA split1、shared-expert down/gate-up仍依赖未定，grouped GEMM tight语义图完整但工作量问题未关闭。总计18/18建图，不改写冻结272项扫描的194 complete统计。

### 四代表正式端到端回归

使用 `tools/scan_middle_ir.py` 正式 paired-IR/profile入口，两个CPU worker，每例360秒时限；没有GPU/NVCC/NCU/CUPTI。

| case | latency（微秒） | Phase / dependency 数 | 进程总耗时（秒） |
|---|---:|---:|---:|
| gemm-ws-f16-8192 | 2356.0859203220186 | 23 / 6 | 15.54 |
| gqa-ws-f16-s8192-h16-kv4-d128 | 856.0179174004867 | 163 / 521 | 188.43 |
| gelu-regcopy-bf16-67108864 | 71.23139047619047 | 3 / 2 | 8.38 |
| sum-simple-f16-8192x8192 | 36.04919999999999 | 5 / 4 | 6.27 |

全部native complete，compute/access partial均0。与manifest末版同配置基线相比：五份完整IR、latency、上表数量精确相同。完整profile/bundle不字节相同：新增出现位置/表达式用途及提取器版本，旧stable_id和相关摘要改变，采集耗时也不同；不声称旧派生图可直接复用。

原始路径均在远端R1独立目录：`r1-semantic-replay/`、`r1-fixed-representatives/`、`r1-representative-comparison.json`。比较脚本为manifest目录的 `compare_representatives.py`，基线 `/home/ang.gao/manifest-contracts-20260921-uwSfkN/manifest-fixed-representatives/`。本地Temp副本 `r1-semantic-results.json`、`r1-fixed-results.json`、`r1-representative-comparison.json`。调查脚本在独立copy-origin实验checkout的 `tools/probe_semantic_replay.py`，只调用capture/build_source_dag，不修改产品、不调用成本。

### 全套与打包

本地 `python -m pytest tests -q`：**1533 passed / 272 skipped / 280 subtests passed，325.55秒，无失败**。XML：`C:/Users/AG/AppData/Local/Temp/r1-r4-full-tests.xml`。测试运行期间仅新增的R1末版测试由远端17项另覆盖；没有把本地依赖skip当作真实TileLang通过。

新的root 0.4.0 wheel SHA256：`831dacecacea3adc68874f2dfe236a1f6fd9032a7066f9424683043162e623ae`。在 `Temp/r1-r4-wheel-20260921/venv` 配合manifest阶段已验证的runtime 0.4.0 wheel离线安装，pip check通过；隔离导入新增occurrence模块、中央manifest codec和runtime CLI成功，未导入TileLang、TVM、torch或TileSight。未重建未修改的runtime wheel，不重跑其全部硬件采集。

`git diff --check`通过。尚未commit/push。独立终审结论见 [R1代码审阅](../plans/middle-device-failure-remediation-r1-code-review-20260921-cn.md)；本节不扩展到下一组依赖/同步修复。
