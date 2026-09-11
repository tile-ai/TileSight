# M0 独立审阅：PASS

日期：2026-09-11。审阅者：独立会话 `review_m0_freeze`。审阅范围仅为正式重构前的真实工作树冻结；不批准尚未实施的 M1–M6 结构变更。

受审分支为 `refactor/central-contracts-20260911`，HEAD 和 `refactor-baseline-20260911` 均解析为 `2357b7691f130e8fe62515c1b67d3db6470d9521`。开始审阅时工作树干净。本审阅仅新增此文档；未运行冻结/捕获脚本，未修改主目录、源代码或 fixture，未操作远端、GPU、NCU 或 live 扫描。

## 来源与冻结闭包

独立读取执行计划、完整解析 manifest，审阅源工作树补丁及三个冻结/捕获/校验脚本，并按 manifest 的明确文件列表重新计算哈希：

- 主目录 HEAD 为 `819369d898c8ea0786e608f249dca7aa8a32e3dd`，其上 13 个 tracked 修改及 29 个 untracked 文件中，采用 27 个文本文件、排除 2 个 tar.gz；42 项实际路径与 adopted/excluded 集合完全一致。
- 469 个 src/tests/tools/examples/pyproject 文件在主目录、受审副本分别计算 UTF-8 换行归一化 SHA256，全部与 manifest 的 canonical hash 一致；469 个主目录文件原始字节 hash 也一致。40 个采用项在源目录与副本的原始字节 hash 全部一致，包含固定 NCU 实验的 4 个文件。
- `source-worktree.patch` 原始 SHA256 为 `5180575b0c6e5f6b725a91545d9534822f4dc62f00b2946cf37c3d9b02ade670`，符合 manifest。与旧 HEAD 比较，生产 src 只有所采用的 4 个既有修复文件变化，无目录结构迁移；其余新增测试、工具和冻结产物符合计划。
- 两个排除归档的源文件 hash 与记录一致，副本对应路径不存在：`gqa-dense-ws-cupti-20260910.tar.gz` 为 4,093,794 字节，`gqa-typed-copy-correction-20260910.tar.gz` 为 23,017,101 字节。
- 冻结脚本通过 Git 跟踪清单及 `ls-files --others --exclude-standard` 选择文件，明确限制路径、文本后缀与大小；未发现遍历 ignored 凭据、env、缓存或 live 扫描目录的复制路径。原已提交树通过本地 clone 继承，新增内容有清单闭包。本次核验只读取清单和指定 GQA 文件，不扫描这些 ignored 目录。

因此，`819369d` 是来源工作树的父基线；实际受审对象是包含最新 typed-copy 与入口兼容修复的 `2357b769`，不存在误用旧 HEAD 作为正式迁移行为基线的问题。

## 固定 oracle 与独立复现

三个输入/预期文件已在 baseline commit 中跟踪。记录原始字节 SHA256，供后续阶段审阅对照：

| 文件（位于 `tests/fixtures/refactor/`） | SHA256 |
|---|---|
| `oracle.json` | `e8960bf71bb3d2b130d5e3329be8aa5c94f65618abb3332bbaaaefe73ddf50d5` |
| `source-reports.json` | `06299bfbb47ac52237db2f22d5cc6a3d5beacd56c3fb30fde113f689537c078f` |
| `gqa-typed-copy-bundle.json` | `fa989e57daabbb1f1739a7bdf80bce8f078a02b62a6466d575a2b8a4867f9ce4` |

GQA 文件与主目录明确来源 `artifacts/gqa-typed-copy-20260910/final/result-8192/bundle.json` 原始 hash 相同，3,341,718 字节；`resolved_schedule.phases` 为 172，facts_digest 与计划的 `ff53d4ef129351f01c9e6c53a66dc45e4b9b84e70711d4f407e0e069fcb7d4a5` 一致。此次未读取或复制 23 MB profile。

独立执行 `python tools/refactor/check_baseline.py --with-gqa`，退出码 0：8 组预期全部匹配，GQA strict decode/reencode 完全一致。覆盖 5 类报告的 payload、完整 view、HTML 和共 51 个 CSV hash；surface、descriptor、6 个真实 handler 注册；三种 typed-copy dtype；最小 bundle；有限 pipeline 与同步计划。

在 Python 3.14 下显式设置本副本 `src` 和仓库根为 PYTHONPATH、同级 `TileSight_author` 为 TILESIGHT_SOURCE_ROOT，并禁用 bytecode 和 pytest cache，独立执行：

```text
python -m pytest -q -p no:cacheprovider tests/test_typed_copy_conversion.py tests/test_tileops_entry_provider_v2.py tests/test_source_report_rendering.py tests/test_source_pipeline.py tests/test_source_pipeline_periodic.py
47 passed in 4.88s
```

捕获脚本在 oracle 已存在时于写入前拒绝执行，校验脚本只读存档 expected，再生成当前 observations 比较。后续阶段应保留本提交中的三个 fixture 字节不变；校验脚本本身不验证 Git 锚点，也不阻止人工改写 expected，因此每阶段独立 review 仍须核对这些文件未变化。此项是已有冻结纪律的具体执行要求，不是本次阻断。

## 结论边界

M0 PASS，无阻断，可进入 M1 独立实施与审阅。当前证据证明来源冻结和上述 CPU 行为基线可复现；GQA 大图验证是 codec 等价，不能单独证明完整数值模型等价。后续 model 阶段仍须执行计划中的同输入 work/cost gate。未将本次 47 项定向测试表述为全仓测试、GPU 精度验收或全部 kernel 支持。
