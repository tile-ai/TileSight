# Maintainability Catalog Stage B B0 实施报告

> 实施日期：2026-08-30
> 设计基线：Stage B v0.2（DESIGN PASS）
> 阶段结论：`CODE PASS`

## 1. 本阶段交付

B0 只冻结数据合同和纯函数，不扫描代码、不分配 catalog owner，也不进入普通 `profile(...)` 路径：

- `catalog.inventory.types`：observation、scanner run、capture、reconciliation、manifest、display hint 和
  field evidence 的 frozen/strict contracts；
- `catalog.inventory.codec`：capture、reconciliation report 和 manifest 的显式 strict codec 与 payload-only
  digest factory；
- `catalog.inventory.condition_evaluator`：绑定 versioned field registry 的三态条件求值器；
- `tests.test_catalog_inventory_b0`：合同、codec、digest、schema、import isolation 和 Strong Kleene 真值表测试。

`catalog.inventory` 是内部子包，没有从 `tilesight_for_tilelang.catalog` 或顶层 public API 重导出。

## 2. 已冻结的关键边界

### 2.1 数据与身份

- normalized observation value 只允许 null/string/integer/boolean 和递归同质 tuple；
- float、`Path`、set、任意 object、未知字段和非精确 enum 类型全部拒绝；
- repository path 必须是 normalized POSIX relative path；
- observation、evidence、scanner run、source revision、issue、surface proof 和 relation evaluation 使用稳定排序；
- capture/manifest digest 只覆盖 payload；timestamp、host 和 display location 位于 envelope；
- `DisplayLocation` 不保存 snippet，也不进入 payload digest。

### 2.2 发布模式与版本

- `PUBLISHED` 禁止携带 worktree diff digest；
- `PREVIEW` 可以表示 clean preview，也可以携带 dirty-worktree digest；
- inventory 与 compatibility manifest 使用独立 `1.0` schema；
- 未知 major、未来 minor、没有 migrator 的旧 minor均 fail-close；
- catalog schema 继续独立绑定，不因新增 inventory wire contract 被隐式升级。

### 2.3 Condition evaluator

- unknown Field ID 是 catalog/schema error，不伪装为 unresolved；
- field 已知但对应 stage evidence 缺失才是 unresolved；
- operator、evidence stage、predicate value 和 evidence value 都按 `FieldDescriptor` 验证；
- `AllOf`、`AnyOf`、`Not` 使用完整 Strong Kleene 三态逻辑；
- evaluator 是纯函数，不改变 routing 或现有分析结果。

## 3. Gate 结果

```text
B0 定向测试       11/11 OK
全仓 unittest      344 OK, 11 skipped
新增范围 Ruff      OK
新增范围 format    OK
新增范围 compileall OK
Stage A digest     8df7f224ec010c8f9dafba8fc779437fddaa380727e38ee66a9e8104f4dee7d7
顶层 public API    未扩张
TileLang/CUDA/tests import isolation OK
```

第一次运行全仓 unittest 时没有设置 `PYTHONPATH=src`，导致三个 CLI worker 子进程找不到源码包；使用与安装态等价的
`PYTHONPATH=src` 后三项单测和全仓测试全部通过。这是 gate 命令环境问题，不是 B0 回归。

直接对整个历史仓库运行默认 Ruff 会报告 165 个既存问题，主要位于旧 experiments/tests。B0 没有借机批量修改它们；
新增五个文件的 Ruff/format gate 为零问题。B5 前必须明确清理全仓或冻结受控 lint scope。

## 4. 独立审计

第一个独立 session 未在限定范围内收敛且没有给出结论，因此不计为有效审计。第二个全新只读 session 独立检查代码并
复跑定向测试、全仓测试、Ruff、format、compileall 和 Stage A digest，结论为：

```text
CODE PASS
```

唯一非阻断建议是增加 manifest `generated_at_utc` 改变但 digest 不变的显式双实例测试。当前 codec 已明确只对 payload
求摘要；为保持审计对象不漂移，本阶段不在 PASS 后追加代码修改，可在后续测试维护时补充。

## 5. B1 进入条件

- B0 contracts 与 codec 不再随 scanner 实现临时改变；
- B1 scanner 只能产生 observation，不能创建 catalog owner；
- semantic/physical inspection 必须从现有 runtime registry 生成，禁止第二份注册表；
- B1 不实现完整 reconciliation policy、manifest publication 或 generated docs。
