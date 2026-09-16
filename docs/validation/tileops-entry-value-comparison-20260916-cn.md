# 固定测例输入比较修复验证

## 修改范围

基线为 `e4569bed9f86059064e36221a2f7d8f14b03222b`。唯一实现修改是 `tools/tileops_cases/source_entry.py`：调用已有 `contracts.canonical_json`，比较冻结前后的输入内容，而不是直接比较 Python 容器。没有修改模型、kernel、测例参数或公共冻结合同。

数组顺序、字段、shape、数值和标量类型仍参与比较；真实差异在调用 builder 之前报错。对象键的插入顺序不参与比较。

## 已完成检查

- Windows 本地：新测试及两个现有工具测试文件，共 **47 passed**。
- 183 隔离环境：同样 **47 passed**。
- 新增测试中的全表检查覆盖全部 **272** 项，经过真实 `KernelEntry` 冻结，mock 的只有 kernel builder。这证明入口比较成立，不代表 272 项模型都成功。
- 独立 session `semantic_closure_design_review`：设计 **DESIGN PASS**、代码 **CODE PASS**；审阅者另跑新增测试，**17 passed**。
- 模型重跑结束后，同一独立 session 读取全部 32 项日志及结果，再次核对本报告：**PASS**，分类及成功口径无阻断问题。
- `git diff --check` 通过。

测试命令：

```text
python -m pytest tests/test_tileops_source_entry_values.py tests/test_explicit_tileops_cases.py tests/test_tileops_runtime_suite.py -q --tb=short
```

## 原 32 项模型重跑

服务器隔离目录：`/home/ang.gao/tileops-input-compare-20260916-unUvw3`。

代码为上述基线加本次工具修复。TileOps 固定于 `ec7637d9bc886aceb861a4c99782ac9b42c614cf`，TileLang 为 v0.1.12，TileSight 为 `48e4158459bee5df830ae4ab7dda541edaa3dc4d`。使用 183 的 `tilesight-tl012` 环境。

运行正式 `tools.tileops_cases.batch --model-only`，明确选取原来 32 项输入比较失败的 case，不修改其输入。`CUDA_VISIBLE_DEVICES` 为空，`TILELANG_DISABLE_CACHE=1`；不运行 GPU kernel、NCU 或 CUPTI。

结果保存在隔离目录的 `results/`：`batch-request.json` 保存选择范围和选项；`results.json/csv` 保存各阶段状态及原测例；各 case 保留 `model.log` 和已产生的模型文件。原有扫描结果不覆盖。

32 项已全部完成本轮检查，原 `entry scalar values differ from the fixed suite` 错误出现 **0 次**，完整模型结果新增 **0 项**。本次解决的是所有 32 项的入口误拒绝，随后暴露的阻塞并未解决。

| 分类 | 数量 | 首个未通过的边界 |
|---|---:|---|
| A：结果 JSON 写出 | 16 | `ncu.prepare` 已取得 profile payload，但普通 `json.dumps` 不接受 `_FrozenJsonMap` |
| B：work 参数冻结 | 7 | `WorkEvidence.parameter_bindings` 进入 `_freeze_json`，只接受普通 dict |
| C：工作量求值 | 4 | `prepare_manifest → prepare_source_values → require_count` 无法确定必要的数量 |
| D：多个 launch domain | 2 | `SourceValueError: multiple incompatible launch domains` |
| E：输入绑定 | 1 | `SourceValueError: input must identify one external parameter` |
| F：导入需要 GPU | 2 | 上游 GatedDeltaNet 模块导入时查询 CUDA，隐藏 GPU 下报错 |

这里的 A 只说明已产生内存中的 profile 对象；序列化发生在 `status` 和有限正 latency 检查之前，**不能由此判断这 16 项已经算出有效 latency**。Batch 中 `source=complete` 也只表示 manifest 已写出，不代表所有语义与 workload 均完整。

本轮未重新扫描其余 240 项。累计已知完整模型覆盖仍按前轮的 **215/272** 记录，未完成仍为 **57**，但这 32 项的失败原因已被重新定位；不是本轮重新验证了全部 215 项。

## 逐项结果

下表使用原始 case ID；参数、输入表、kernel 路径及符号完整保存在 `results.json` 中，没有改参。

| Case ID | 分类 |
|---|---|
| `rope-position-ids` | A |
| `fp8-lightning-indexer` | C |
| `topk-selector` | A |
| `moe-align-count` | A |
| `moe-align-scatter` | A |
| `moe-align-small` | A |
| `moe-contiguous-tight-scan` | A |
| `moe-contiguous-parallel-prefix` | A |
| `moe-contiguous-parallel-scatter` | A |
| `moe-contiguous-aligned-scan` | A |
| `moe-grouped-gemm-tight` | C |
| `grouped-gemm-nt-m8192-g8` | B |
| `attention-paged-prefill-plain-q8192-cache8192` | A |
| `attention-paged-prefill-fp8-q8192-cache8192` | A |
| `attention-paged-prefill-rope_append-q8192-cache8192` | A |
| `attention-paged-prefill-rope_fwd-q8192-cache8192` | A |
| `attention-paged-decode-nosplit-k8192` | B |
| `attention-paged-decode-split-k8192` | C |
| `attention-paged-decode-bs1-k8192` | D |
| `attention-mha-paged-decode-nosplit-k8192` | B |
| `attention-mha-paged-decode-split-k8192` | C |
| `attention-varlen-s8192` | A |
| `attention-sliding-varlen-s8192` | B |
| `attention-dsa-ws-decode-q1-k8192` | A |
| `attention-dsa-basic-decode-q1-k8192` | B |
| `attention-nsa-compress-s8192-h16-d128` | A |
| `attention-nsa-topk-s8192-h16-d128` | B |
| `attention-nsa-selected-s8192-h16-d128` | B |
| `unmapped-mha-decode-split-8192` | E |
| `unmapped-mha-decode-paged-ws-8192` | D |
| `gdn-production-fused-gdr-s8192` | F |
| `gdn-production-chunk-offsets` | F |

## 证据与后续范围

完整运行目录已复制到本机仓库外的 `../tileops-input-compare-results-20260916/`，保留原始日志、逐项输入及结果。没有改写旧扫描结果。

证据文件 SHA-256：

- `results.json`：`8bdf2a26736652c6194d1c2b77f48520420b353418bbfed03073354f6f48e5a3`
- `batch-request.json`：`8b7d3d3dacbd1a7c51acf2d00604395944fb2aa23908aa1cc341df37550ec250`

建议下一轮先处理 A/B 的统一容器转换边界：公共入口保留不可变参数，下游 JSON 数据接口通过明确转换接收相同内容，不取消字段或类型检查。需要分别验证 profile 写出和 WorkEvidence 接收，不能只改异常文本，也不能把序列化通过等同于模型完整。

C/E 应继续沿实际表达式与参数身份查证；D 保持当前不支持范围；F 属于上游导入及测试入口问题。上述均只记录，本轮没有实施。
