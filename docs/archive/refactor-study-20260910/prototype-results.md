# S2 隔离原型结果

实现与验证完成，独立 S2 review 为 **CODE PASS**，见 [review-s2.md](review-s2.md)。审阅者另一次全新构建复现了全部逻辑结果。

基线 `819369d`，Python 3.14.0 / Windows。`study/build_prototype.py` 仅写本副本 `study/build/` 下新建目录；`src/`、`tests/`、原 pyproject 相对冻结提交零差异。没有更新主线、运行 GPU/runtime 或 push。

最终本轮构建目录：`study/build/prototype-vae8mxj6/`。稳定证据：[manifest](prototype-manifest.json)、[result](prototype-result.json)。manifest 保存全部167个生产Python文件的 canonical hash、fixture hash、AST名称/行区间/片段hash、改写清单、生成文件hash、验证脚本hash、两个wheel hash。生成代码为一次性研究材料，生产代码没有引用它。

| 验证 | 结果 |
|---|---|
| 两个 study wheel 离线构建，干净 venv 安装 | PASS；无 TileLang/TVM/TileSight/原产品包 |
| 生成代码静态import gate（含函数内import） | PASS；contracts不能import model/report/runtime/tools；report不能import model/原产品包 |
| runtime import blocker + 已加载模块检查 | PASS；安装位置确认为site-packages |
| 5种payload完整canonical JSON、完整view、HTML字节、所有CSV字节 | PASS；complete / selected_worst / semantic_incomplete / unsupported / failed，共51张CSV |
| 输入payload不变 | PASS |
| 非法duration NaN/Inf/负数/bool、结果冲突、未知schema | 6项均拒绝 |
| SemanticHandlerRegistration移入数据包，行为注册留study model | PASS；空初态、真实handler绑定、snapshot类型、重复拒绝 |
| CallSurface schema/data分离与原始67条surface | 完整值与resolve身份均一致 |
| 既有surface→descriptor/context对账 | 67条surface、67条descriptor；按既有派生函数比较完整descriptor并核对context，无悬空context |
| 原有source报告测试 | 8 tests PASS |
| 生产源目录保持冻结 | git diff --exit-code 819369d -- src pyproject.toml tests，PASS |

复现命令（在隔离副本根目录）：

```powershell
python study/build_prototype.py
python -c "import sys,unittest; sys.path.insert(0,'src'); r=unittest.TextTestRunner().run(unittest.defaultTestLoader.loadTestsFromName('tests.test_source_report_rendering')); raise SystemExit(not r.wasSuccessful())"
```

生成器每次新建输出目录，不覆盖已有实验。依赖现有 setuptools>=77、wheel、pip 和 venv；不联网安装。wheel ZIP的时间信息可能使重建wheel字节hash不同，不承诺可重复wheel归档；生成源码、fixture与逻辑输出hash需一致。原8项测试输出的预期CLI错误信息属于拒绝行为用例，不是失败。

局限：只验证契约/报告与小注册机制可隔离，不是生产schema迁移；未拆完整vnext_schema、未实现runtime、未运行GPU、未验证模型精度、未做全maintenance/handler闭包（M2）。原源码既有“默认采用最短周期”文字在selected_worst报告中仍原样保留；这是已登记旧内容问题，不属于本次纯搬迁验证的修复。未来M1仍须验证旧新import是同一class对象、数据资源打包及真实生产facade惰性导入。

初轮 `prototype-ge0r9s1u` 已通过同样行为检查，但尚未加入wheel/脚本hash复核；最终证据以 `prototype-vae8mxj6` 为准，旧目录留作可恢复记录，没有删除材料。

独立审阅生成 `prototype-cnod1xcx`，重新验证的sources/extractions/generated/script hashes、surface对账和结果与最终证据一致；两个wheel的ZIP hash按已披露规则不同。该审阅目录清理被平台拒绝，因此保留为ignored的本地审阅产物，没有绕过删除限制；它不进入生产包，也不取代最终证据。
