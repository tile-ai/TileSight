# S2 隔离原型独立审阅

审阅日期：2026-09-10  
冻结基线：`819369d898c8ea0786e608f249dca7aa8a32e3dd`  
最终证据目录：`study/build/prototype-vae8mxj6/`

审阅范围：`study/build_prototype.py`、`study/verify_isolated.py`、`prototype-results.md`、`prototype-manifest.json`、`prototype-result.json` 及最终生成物。审阅只判断 S2 的隔离可行性实验是否可信，不把它解释为生产重构、完整 schema 迁移、模型精度验证或 runtime 实现。

## 结论

**CODE PASS**

S2 已证明两个有限结论：现有 source-profile/v1 报告路径可以在不安装 TileLang、TVM、TileSight 和原产品包的环境中拆成纯 contracts/report wheels；语义 handler 的数据 schema 与运行注册行为可以分离。未发现引用原产品包、漏比主要输出、绕过冻结基线或把实验能力冒充生产能力的情况。

## 独立复核结果

### 1. 冻结输入与生成证据

- 当前 HEAD 等于冻结基线，`src`、`pyproject.toml`、`tests` 相对基线无差异。
- manifest 共记录 168 个输入源码条目：167 个生产 Python 文件，以及生成 fixture 使用的 `tests/test_source_report_rendering.py`。167 个生产文件与当前 `src/**/*.py` 集合一一对应，未缺失，canonical hash 全部匹配。
- 生成器对实际抽取文件先比较工作树 canonical 文本与 `git show <baseline>:<path>`；AST 提取记录定义名、起止行与片段 hash。31 个抽取记录和 17 个生成文件均被 manifest 绑定。
- 两个 study 脚本与两个 wheel 的 hash 被最终 manifest 记录；隔离验证器重新检查生成文件、脚本和 wheel。提交到 docs 的 manifest/result 与最终构建目录对应文件 JSON 内容相等。
- manifest 没有宣称 wheel ZIP 可跨重建保持字节 hash；这与 wheel 内时间元数据的现实一致，不影响生成源码与逻辑结果复现。

### 2. 报告等价性没有只比较少数字段

验证覆盖五个 source-profile/v1 payload：

- `complete`；
- `selected_worst`；
- `semantic_incomplete`；
- `projection_unsupported`；
- `failed`。

每个 case 都比较了输入 canonical JSON、完整 dataclass view、HTML UTF-8 字节以及每张 CSV 的完整字节；表格数分别为 11、11、11、9、9，总计 51 张 CSV。验证还确认转换前后输入 payload 不变。

六个拒绝 case 覆盖 NaN、Inf、负数、bool duration、结果与 selected native latency 冲突、未知 schema，均被拒绝。原生产路径的 8 个 source report tests 也独立通过。

这足以支持 S2 的“现有 source 报告行为可被纯 report 包复现”结论。它不表示其他旧 AdapterProfileReport 或未来 RuntimeResult 报告已经迁移。

### 3. 安装与依赖隔离真实成立

- contracts 与 report 分别构建为独立 wheel；report 通过声明依赖安装 contracts，不依赖源码路径覆盖同名包。
- 新建 `--without-pip` venv 后使用本地 wheel、`--no-index` 安装，未通过网络补依赖。
- 验证进程使用 `python -I`，两个包的 `__file__` 均位于该 venv 的 site-packages。
- 静态 AST gate 遍历函数内 import；contracts 不导入 report/model/runtime/tools 或外部模型库，report 不导入 study model、原产品包或 TileLang/TVM/TileSight。
- 运行期 finder 主动拒绝 TileLang、TVM、TileSight 和 `tilesight_for_tilelang`；加载后模块表中不存在这些包。独立 venv 中也找不到原产品包和 study model，因而 report 无法借它们完成测试。

### 4. Registry schema 与行为确实分开

- `SemanticHandlerRegistration` 位于 contracts wheel，只有规范化文本字段和数据校验。
- handler 表、注册/查询、snapshot 和重复拒绝行为位于 study model 模块；空初态、真实函数绑定、snapshot 类型和重复 key 拒绝均实际运行验证。
- study model 不是生产 wheel，也未被 report wheel 使用，符合原型停止边界。

### 5. 67 条 call surface 对账可信但范围受限

- 67 个原 `CallSurface` 值被完整冻结；study catalog 的序列化值、key lookup 和对象身份行为一致。
- 原 67 个 descriptor 均与生产 `_surface_descriptor(surface)` 的结果相等，并逐项核对 54 个拥有 accepted context payload 的 surface；不存在悬空 context key。
- 该检查正确复用了既有默认派生规则，因此不会错误要求可选的 work/category/result 原值与派生值保持 `None` 相等。
- manifest 明确说明这只是现有 surface→descriptor→context 对账；完整 handler/maintenance catalog closure 仍属于 M2，没有被虚报为 S2 成果。

### 6. 全新构建复现

审阅者另行运行了一次 `python study/build_prototype.py`，生成 `study/build/prototype-cnod1xcx/`。新构建再次完成两 wheel 离线安装及隔离验证。

与最终证据 `prototype-vae8mxj6` 比较：baseline、168 项输入 source、31 项 extraction、17 项 generated、study script hashes、67-surface reconciliation、`expected.json`、`surfaces.json` 和 result JSON 全部相等。wheel 名称相同，wheel ZIP hash 因时间元数据不同；这正是结果文档已经披露的非承诺项。

## 边界确认

本次 PASS 不代表：

- 生产 `src/` 已按新目录迁移；
- 生产旧/新 import 已指向同一个 class 对象；
- 9483 行 vNext schema 与 model-owned validators 已完成拆分；
- 全 semantic handler/maintenance catalog closure 已完成；
- runtime 已实现；
- GPU、TileSight 数值或模型精度已验证；
- 已知的“默认采用最短周期”报告文字问题已修复。

这些限制在 `prototype-results.md` 与 result 的 `runtime_implemented=false`、`production_migrated=false` 中均得到诚实表达。

## 非阻断建议

1. S3 汇总时记录：静态 forbidden-import 名单当前按本原型实际包名工作；正式 CI 应从目标依赖图生成允许名单或显式加入 `tilesight_study_runtime`，避免未来新增近似包名漏检。
2. 正式 M1 的 fixture 应继续使用存档 payload，而不在同一执行中由待迁移生产实现生成 expected；本次由冻结基线实现生成 oracle 合理，但生产迁移需要独立存档避免 old/new 同改。
3. docs 中的 manifest/result 是未加顶层签名的可审阅证据，不应被描述为防恶意篡改的供应链证明；正式 CI 可发布构建日志和 artifact digest 形成更强闭包。

## 后续许可

可以进入 S3 整理证据、限制、GitLab 协作方式和正式迁移 MR 次序。仍不得因本次 PASS 直接修改主仓生产代码、执行全面迁移或宣称 runtime 已交付。
