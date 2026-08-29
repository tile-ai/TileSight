# Maintainability Catalog Stage A 实施报告

> 实施基线：`f82dd24`（vNext Phase 0–3）
> 实施日期：2026-08-29
> 设计依据：[`maintainability-catalog-design-cn.md`](../maintainability-catalog-design-cn.md)

## 1. 结论

Stage A 的代码实现已经完成，并经五个相互独立的只读审计 session 迭代至 `CODE PASS`。

本阶段建立的是可执行的维护目录和完整性合同，不改变现有 semantic、physical、schedule 或 cost
路由。当前 catalog 基线包含：

| 对象 | 数量 |
|---|---:|
| fields | 3 |
| surfaces | 11 |
| components | 22 |
| rule families | 10 |
| rules | 11 |
| relations | 7 |
| permanent tests | 11 |
| H200 gates | 2 |
| kernel coverages | 2 |

当前确定性 snapshot digest：

```text
sha256:8df7f224ec010c8f9dafba8fc779437fddaa380727e38ee66a9e8104f4dee7d7
```

## 2. 已实现内容

### 2.1 冻结的 catalog contract

`src/tilesight_for_tilelang/catalog/types.py` 定义了冻结且严格校验的 metadata：

- `TileLangSurface` 与 `ArtifactInstructionSurface`；
- `ComponentDescriptor`；
- `HardeningRule` 与 `RuleFamily`；
- `SurfaceRelation` 及有限、不可 `eval` 的 condition AST；
- `TestDescriptor`、`KernelGateDescriptor` 与 `KernelCoverageDescriptor`；
- 五种集中定义的 `FallbackPolicy`；
- 版本化 field registry。

所有长期身份使用稳定 ID；source locator 使用 repository、revision、path 和 symbol，不把易变行号写入
identity。

### 2.2 单一事实源与中心 registry

真实 generated-CUDA regex 已封装为 `ArtifactPatternProvider`。Extractor 直接消费该 provider，catalog
surface 也从同一对象读取 surface ID、fallback、fingerprint family 和 emitted physical kinds，不再维护
第二份描述。

中心 registry 支持：

- 稳定 ID 正向查询；
- surface、rule、component、test、gate 的反向 impact query；
- 重复 ID、重复 selector 和重复 provider authority 的 fail-close；
- 冻结 snapshot 和确定性 digest。

对于 callable-membership selector，同一个 registry function 可以合法提供不同 call identity；provider
authority key 因而包含 membership value。对于 executable provider，同一 provider symbol/mode 只能有一个
authority declaration。

### 2.3 Canonical fact vocabulary 与闭包

`catalog/facts.py` 集中定义 Stage A fact kinds。Validator 同时检查：

- component consumes/emits 只能使用登记的 fact kind 或 surface ID；
- surface 声明的每个输出都必须由 provider component 产生；
- 独占消费单个 surface 的 provider，其输出也必须全部由该 surface 声明；
- shared generated-CUDA provider 不应用独占反向闭包；
- rule authority facts 必须能由关联 component 的 consumes/emits 绑定；
- provider component 必须反向引用其 surface。

GEMM 和 WGMMA GEMM surface 均显式声明 `semantic.mma_lowering_policy`，与 decoder 的真实输出一致。

### 2.4 人工基线

TileLang v0.1.12 首批登记六个 builtin semantic surface：

```text
copy / tma_copy / fill / gemm / wgmma_gemm / reduce
```

H200 generated-CUDA 首批登记五个 artifact surface：

```text
WGMMA / TMA / AllReduce / register policy / launch bounds
```

Binary metadata 与 runtime occupancy 已登记 component；其细分 surface、Sum/FFT kernel coverage 和全仓
inventory 明确延后到 Stage B，不在 Stage A 冒充完成。

### 2.5 完整性 validator 与永久测试

完整性工具同时验证：

- ID/reference/provider/fact/relation/gate/coverage closure；
- 每个已登记 surface 至少有 tested rule 或 real-kernel gate；
- 每条 reject/partial rule 至少有匹配 failure policy 的 `synthetic_negative` permanent test；
- test descriptor 与 decorator metadata 一致；
- unittest 能真实 discovery 该 test、该 test 未 skip 且实际执行通过；
- gate runner 路径、语法和 case 名存在；
- snapshot source digest 与迁移后 current digest 分开保存和校验。

永久负向测试覆盖了 handler membership 缺失、重复 selector/provider、surface/provider 双向输出不闭合、
relation gate 缺 endpoint、field schema 失配和 snapshot 迁移等合同。

## 3. 独立审计收敛记录

### Audit 01

第一轮指出三个主要架构问题：provider metadata 尚非真正单一事实源、surface/component 输出缺少 canonical
闭包、全局 semantic rule 被 GEMM decoder 特化；另指出 test discovery、snapshot migration digest、field
版本和 gate runner 等缺口。

修复采用中心机制，而不是 kernel hotfix：

- 引入真实 `ArtifactPatternProvider` 和唯一 authority gate；
- 建立 canonical fact vocabulary 和双向引用闭包；
- 增加通用 census/program-tree components；
- 六个 builtin semantic surfaces 统一纳入 coverage rule；
- 永久测试改为真实 discovery 和 execution；
- snapshot 同时记录 source/current identity。

### Audit 02–04

后续审计继续发现并关闭：

- 同一 surface 内完全重复 selector 未被拒绝；
- registered-surface rule 缺少负向测试；
- 负向测试没有真正模拟 live handler 缺失；
- GEMM surface 漏声明 MMA lowering policy；
- 双向 output closure 初次插入时出现只检查最后一个字段的缩进回归。

每项均增加了相应永久负向测试。最后一项额外使用“从 provider 删除非末尾 contraction 输出”的构造，证明
正向检查会逐项执行。

### Audit 05

第五个全新 session 给出 `CODE PASS`，并额外确认：

- 非末尾 provider output 缺失会触发 `CATALOG_SURFACE_OUTPUT_UNPRODUCED`；
- exclusive reverse closure 不会过度约束消费五个 artifact surfaces 的 shared generated-CUDA provider；
- catalog tests、completeness 和 permanent test execution 全部通过。

## 4. 验证结果

### 4.1 本地合同与全仓回归

```text
Catalog contract tests: 14/14 passed
Registered permanent tests: 11/11 passed
Catalog completeness: valid=true
issues: []
gate_runner_issues: []
test_claim_errors: []
test_execution_errors: []

Full repository:
Ran 333 tests in 34.920s
OK (skipped=11)
```

11 个 skip 来自本机未安装 TileLang 的依赖型测试，不是失败。独立 H200 gate 用远端 TileLang 环境执行。

Ruff 和 `git diff --check` 均通过；Git 仅报告 Windows 工作树的 LF/CRLF 转换提示，没有 whitespace error。

### 4.2 Wheel 安装态

使用全新的 build venv 构建 `tilesight_for_tilelang-0.2.0-py3-none-any.whl`，再安装到另一个不包含仓库
source 的 venv。安装态结果：

```text
WHEEL_PASS
digest     = 8df7f224ec010c8f9dafba8fc779437fddaa380727e38ee66a9e8104f4dee7d7
surfaces   = 11
components = 22
rules      = 11
tests      = 11
```

### 4.3 H200

183 权威服务器在本轮持续连接超时。按约定改用 192.168.80.101 的 H200 调试，显式以 GPU UUID 选择 H200，
并使用 CUDA 12.8 toolchain。

101 上 GEMM Phase 1–3 fresh-compile gate 通过：

```text
Phase 1 semantic gate: complete
Phase 2 cache_hit: false
Phase 2 counts: (2, 1, 1, 5, 9, 3, 1, 0, 2, 2, 2, 2)
Phase 3 phases: 20
Phase 3 dependencies: 6
Phase 3 execution regions: 31
Phase 3 periodic annotations: 1
PhaseFactIndex: complete
```

101 原有 TileOps checkout `76f35fdf...` 与权威扫描 source 不同，最初造成 Attention structure mismatch
和 helper include context 缺失。随后通过本机中转把固定扫描 workspace
`TileOPs-tilesight-scan@f4e9c3ffa6ae` 同步到新的隔离目录；没有修改 101 原 checkout、expected counts 或
compiler。固定 source 上 Attention Phase 1–3 全部通过：

```text
Phase 1 coverage: complete
Phase 1 operations / controls / regions: 129 / 84 / 333
Phase 1 loops / accesses / contractions: 55 / 270 / 16

Phase 2 cache_hit: false
Phase 2 counts: (2, 1, 1, 10, 9, 4, 0, 0, 2, 3, 3, 2)
Phase 2 fingerprints:
  WGMMA shared-shared + register-shared
  TMA load/store
  four AllReduce variants
  vector/scalar LDST

Phase 3 phases / dependencies: 234 / 239
Phase 3 states / carries / pipeline buffers: 8 / 8 / 2
Phase 3 execution regions / periodic annotations: 354 / 3
PhaseFactIndex: complete
```

这证明先前失败来自外部 source revision 不一致，而非 adapter 代码或 gate 基线。101 的完整输出保存在：

```text
/data3/ang.gao/codex_runs/tilesight-stage-a-attention-f4e9c3/
```

## 5. 审阅入口

建议审阅者依次执行：

```powershell
$env:PYTHONPATH=(Resolve-Path src).Path
python -m unittest tests.test_catalog_contracts -v
python experiments/reproducers/validate_catalog_completeness.py `
  --snapshot tests/fixtures/catalog/stage-a-tilelang-v0.1.12-hopper.json
python -m unittest discover -s tests -q
```

关键实现入口：

- `src/tilesight_for_tilelang/catalog/types.py`
- `src/tilesight_for_tilelang/catalog/registry.py`
- `src/tilesight_for_tilelang/catalog/validation.py`
- `src/tilesight_for_tilelang/catalog/providers.py`
- `src/tilesight_for_tilelang/catalog/builtins.py`
- `src/tilesight_for_tilelang/physical_extractors/tilelang_cuda.py`
- `tests/test_catalog_contracts.py`
- `tests/catalog_coverage.py`

## 6. Stage B 边界

Stage A 没有声称完成全 repo inventory。Stage B 仍需：

- 自动 inventory 生产源码、测试、diagnostics 和 component relations；
- binary metadata/runtime-query 的细分 surfaces；
- Sum/FFT coverage mapping；
- TileLang upgrade diff 与 machine-readable compatibility manifest；
- 文档和 impact report 自动生成。

这些工作应消费当前 catalog contracts，不应再次建立平行 selector、fact vocabulary 或 test coverage 表。
