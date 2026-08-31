# Maintainability Catalog Stage B B1 实施报告

> 实施日期：2026-08-30
> 设计基线：Stage B v0.2（DESIGN PASS）
> 阶段结论：`CODE PASS`

## 1. 本阶段交付

B1 建立强事实 inventory，但不执行 reconciliation、不发布 manifest，也不进入普通 `profile(...)` 路径：

- semantic handler registry 的冻结只读 inspection snapshot；
- physical extractor registry 的冻结只读 registration snapshot；
- 显式、确定性的 `InventoryScannerRegistry`；
- semantic handler、physical extractor、artifact provider 和 permanent test claim 四类 scanner；
- live registry、source/AST、runtime claim 和 catalog owner 之间的正向与负向测试；
- `LoweredTirCheckpointExtractor` 缺失的正式 component declaration。

inspection 结果均由既有 live registry 当场生成，没有维护第二份 handler/extractor 表。Scanner 只产出 observation，
不会自动创建 surface、component、rule 或 test owner。

## 2. 已冻结的关键边界

### 2.1 Scanner authority 与失败状态

- scanner ID 与 `(ObservationKind, scope)` authority 在 freeze 时必须唯一；
- `scanner_id`、`scanner_version`、`scope_id` 和 `observation_kinds` 在 scan 前后均与冻结 registration 全等；
- observation kind 越过冻结 authority 时 fail-close；
- 某一对象或模块无法取证时保留其他成功 observations，并返回 `PARTIAL + INV_SCANNER_PARTIAL`；
- 整个权威 scope 无法扫描时返回 `FAILED + INV_SCANNER_FAILED`，不能以空 `COMPLETE` 冒充“没有对象”。

semantic/physical scanner 的 evidence 边界覆盖 import、symbol lookup、source-less object、文件读取和 repository scope
失败。Artifact module 初始化抛出的任意普通 `Exception` 在 `import_module` 边界归一化；`KeyboardInterrupt` 与
`SystemExit` 不被吞掉。

### 2.2 Artifact 扫描边界

Artifact module roots 是以下两者的确定性并集：

```text
live physical extractor registration modules
∪ catalog-declared ArtifactInstructionSurface provider modules
```

这消除了“catalog 不知道新 module，因此 inventory 也永远扫描不到它”的循环盲区：

- provider 使用 `type(value) is ArtifactPatternProvider` 的 exact-type runtime inspection；
- known fingerprint 直接由 provider 对象生成；
- bare regex candidate 仅来自同一 module 的 module-level direct `re.compile` AST declaration；
- imported compiled regex 不冒充本 module declaration；
- candidate 只进入 review inventory，不自动获得 catalog owner。

### 2.3 Permanent test claim

- 扫描范围限定为 tests root 下的 `test_*.py`；
- AST 支持直接 decorator 与静态 import alias；
- runtime 验证 exact `CatalogTestClaim`、unittest discovery、skip 和执行结果；
- source/runtime 不一致、未登记 claim、skip 或 unresolved symbol 均显式降低 completeness；
- tests root 缺失直接返回 `FAILED`。

## 3. 实际 Inventory 基线

在当前 Stage A repo 上四类 scanner 均为 `COMPLETE`：

```text
semantic handlers                 6
physical extractor registrations 5
artifact providers                6
known fingerprints               10
bare regex review candidates     17
permanent test claims            11
```

真实 handler、extractor、provider、fingerprint 和 permanent claim 均能映射到唯一 catalog owner；bare regex
candidate 按设计不参与 owner 闭包。

## 4. Catalog 基线的可解释变更

B1 通过 live physical registry 发现 `LoweredTirCheckpointExtractor` 已在默认运行路径注册，但 Stage A catalog 缺少
对应 component。修复方式是增加正式 descriptor，而不是给 scanner 添加例外：

```text
component count  22 -> 23
old digest       sha256:8df7f224ec010c8f9dafba8fc779437fddaa380727e38ee66a9e8104f4dee7d7
new digest       sha256:9237ec4b6e949e9bb3c833dd835d254fdbcc1a54fce9045e1589e64f7c102928
```

checked-in Stage A fixture 已由正式 snapshot 工具重生成；其他 catalog counts 与行为没有变化。

## 5. Gate 结果

```text
B1 定向测试               17/17 OK
B0 + B1                  28/28 OK
Catalog contracts        14/14 OK
全仓 unittest             361 OK, 11 skipped
Catalog completeness     valid=true, zero issues
Catalog snapshot digest  sha256:9237ec4b6e949e9bb3c833dd835d254fdbcc1a54fce9045e1589e64f7c102928
受控范围 Ruff             OK
受控范围 format           OK
受控范围 compileall       OK
git diff --check          OK（仅既存 Windows line-ending warning）
普通 public import        不加载 inventory scanner modules
```

全仓默认 Ruff 仍有 B0 已记录的历史债务；B1 没有借机修改旧 experiments/tests。B5 前仍需完成受控 lint scope 或
全仓清理决策。

## 6. 独立审计收敛

三次审计均来自新的只读 session：

1. 第一轮 `CODE FAIL`：发现 frozen kinds 可漂移、source/import failure 会逃逸、artifact catalog-rooted 循环盲区，
   以及裸 regex 没有按 AST declaration 扫描；
2. 第二轮 `CODE FAIL`：前三项已闭合，但以真实 `builtins.len` 反证出 `inspect.getsourcefile()` 的 `TypeError`
   仍会逃逸；
3. 第三轮重新运行全部 gate，并用独立脚本穿过真实 import/source 边界，结论为：

```text
CODE PASS
```

第三轮额外确认：artifact module 的 `RuntimeError` 初始化失败返回 `PARTIAL` 且保留成功 observations；
`KeyboardInterrupt/SystemExit` 正常传播；source-less semantic/physical 对象返回 `PARTIAL`；live/catalog roots、
imported regex 排除和越权 kind 拒绝全部符合合同。

## 7. B2 进入条件

- B1 observation 与 scanner authority 合同冻结，不随 B2 AST visitor 临时改变；
- B2 diagnostic emission 与 test expectation 必须分离；
- projector scan 只允许 bounded resolver/validator roots，不按名字猜分类；
- parse/import/file/dynamic binding failure 必须保留 unresolved 或 partial/failed；
- B2 仍不实现 reconciliation severity、manifest publication、legacy 删除或 profile 路由修改。
