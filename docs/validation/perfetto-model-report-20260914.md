# Perfetto model report validation

Baseline `474b45b1c8c027c8d722ebcc00cb7722a6d95fed`; independent branch
`feat/perfetto-model-report-20260914`, worktree
`C:/Users/AG/新建文件夹/tilesight-for-tilelang-perfetto-20260914`.
This does not include or validate the sibling shuffle/dependency edits.

The independent design review passed before implementation, after clarifying
worst timing validation, imported flow evidence, quantization-aware track
assignment and missing GQA periodic data. See
[design review](../design/perfetto-model-report-review-20260914.md).

## Implemented behavior

Two public functions in `tilesight_for_tilelang.report` build/write source-model
Chrome Trace JSON. No model, cost, DAG, scheduler, runtime or shared view changes.
Each output selects one loop and scenario and expands at most 32 repetitions,
bounded by known loop iterations. Completion and resource service remain separate.
Missing evidence yields explicit omissions or metadata-only output. Existing
atomic publication and exclusive target locking protect output files.

## Checks

Focused transformation/publication tests: 10 passed. Combined existing source
HTML/CSV, renderer and frozen report-import checks: 34 passed, one failed.
The existing boundary failure is:
`test_source_profile_contract_tracks_producer_root_fields`. Baseline producer
`model/api.py` already emits `work_observability`, while baseline
`SourceProfilePayload` omits it (the optional document subclass has it).
An AST comparison of both files read directly with `git show 474b45b:<path>`
independently reproduces the extra producer field. Both files are unchanged by
this work. This unrelated inconsistency is recorded,
not repaired in the report feature branch.

Official import tests: 8 passed using PyPI `perfetto==0.58.2`, its checksum-pinned
Windows x64 Trace Processor v57.2. SDK installed only under temporary validation
directory; no product dependency. Tests compare imported phase/resource times to
JSON within the importer's 1 ns precision, check every flow's source/target
phase and repetition identity, verify dependency evidence exists in imported
slice args, and require no nonzero warning/error/fatal statistics.
Zero-duration, overlapping and subnanosecond-period synthetic schedules pass.

External evidence, read-only:
`C:/Users/AG/新建文件夹/tilesight-scan-101-20260911/incomplete-diagnosis/shuffle-r1-evidence/replay-r1`.

| Input | Scenario | Phase slices | Resource slices | Flows | Coverage |
|---|---|---:|---:|---:|---|
| GEMM | best | 72 | 64 | 58 | 4 synthetic repetitions of 128 |
| GEMM | worst | 72 | 64 | 58 | 4 synthetic repetitions of 128 |
| GQA | best | 0 | 0 | 0 | metadata only; no periodic starts |
| sum | best | 0 | 0 | 0 | metadata only; no periodic starts |
| GELU | best | 0 | 0 | 0 | metadata only; no periodic starts |

GQA contains 1812 finite native phases without periodic start times. Eleven
existing GQA-named source/report artifacts under the scan directory were checked;
none had periodic loops. This feature cannot claim a warp-specialized GQA phase
timeline from those inputs. Native totals remain inspectable evidence only.

Importer command (temporary SDK on PYTHONPATH):

```powershell
$env:PYTHONPATH='src;<temporary-sdk-directory>'
$env:TILESIGHT_PERFETTO_EVIDENCE='<replay-r1-directory>'
python -m pytest tests/test_report_perfetto_import.py -q
```

Browser/UI inspection was not performed: this session has no browser automation
tool. Official Trace Processor import and endpoint validation are the evidence
for format compatibility, not a claim that the UI was visually inspected.

Wheel build succeeded with `python -m build --wheel --outdir <temporary>/wheels`.
The wheel was installed with `pip install --no-deps --target <temporary>/installed`.
A `python -I` process from outside the repo, adding only that installation,
exported all five real-input/scenario combinations successfully and asserted
that no model, TileLang, TVM, Torch or TileSight backend module was imported.

User-openable generated outputs are outside git at
`C:/Users/AG/新建文件夹/tilesight-perfetto-evidence-20260914`:
`gemm-best.trace.json`, `gemm-worst.trace.json`, `gqa-best.trace.json`,
`sum-best.trace.json`, `gelu-best.trace.json`. No original evidence files were
copied into this branch. Validation SDK/wheel live under
`C:/Users/AG/AppData/Local/Temp/tilesight-perfetto-validation-2f1a_szt`.

Final independent code review passed; see
[implementation review](perfetto-model-report-code-review-20260914.md).
The reviewer independently reran 18 new tests and 12 additional probes covering
missing/unsupported evidence, structural errors and timestamp expansion bounds.
The final source digest uses the existing compact identity codec, consistent
with the HTML/CSV source view digest; JSON publication uses the separate pretty
document codec.

## 发布前复核（2026-09-14）

主 session 重新检查全部导出实现、公共接口、文档及测试。远端 main 在复核时仍为
`474b45b`；本功能不修改模型、runtime 或主工作树中的 shuffle/dependency 文件。
本次发布可直接从该基线快进，但不代表其他未提交修改已经完成集成验证。

- Perfetto 转换、官方导入及 source 报告测试：26 passed，无跳过。
- 其余 renderer、validation、report boundary 测试：22 passed、1 failed。
  唯一失败仍为上述 `work_observability` 合同遗漏；从基线 git 对象独立提取 AST
  复现，确认生产端、合同和测试三个文件均未被本功能修改，不以跳过或改预期掩盖。
- 五份冻结 HTML/CSV 及视图的数值/文件摘要验证通过；报告导入不依赖模型后端。
- `git diff --check` 通过。文档明确 Perfetto 直接使用 source payload，HTML/CSV
  使用共享视图，避免“所有渲染器都使用同一视图”的歧义。

结论：可作为周期流水导出功能发布。GQA/Sum/GELU 阶段起点缺失、浏览器视觉检查
尚未执行、既有合同遗漏继续作为明确限制；不将其描述为完整 kernel 时间线支持。
