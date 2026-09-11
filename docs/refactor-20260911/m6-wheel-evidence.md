# M6：本地 wheel 隔离验收

2026-09-11，在 M5 提交 `d51a409faf28e34a4cc9a3846a240ec5a041fcf8` 后的 M6 文档工作树执行。结论：**PASS**。本验收不代表 TileLang/TIR、TileSight 模型执行或 GPU 性能验收；runtime 执行器仍未实现。

## 复用命令与隔离方式

在项目根目录、README 与源码准备好以后执行：

```powershell
python -X utf8 tools/refactor/check_wheel.py
```

也可通过 `--artifacts-parent <短路径父目录>` 指定产物位置；每次使用全新的 `m6-*` 子目录。脚本退出 0 表示所有断言通过，失败退出 1。stdout 输出摘要 JSON，产物中的 `result.json` 另外保留每条命令、cwd、退出码、耗时、完整 stdout/stderr 和报告摘要。脚本不会清理产物，也不会修改 fixture、版本或原工作树的构建缓存。

脚本先复制 `src`、`pyproject.toml`、当前 README 和校准数据到临时构建树，再离线构建：

```text
python -I -m pip wheel . --no-deps --no-build-isolation --no-index --wheel-dir <run>/wheels
python -I -m venv <run>/venv
<venv-python> -I -m pip install --no-deps --no-index <wheel>
<venv-python> -I <run>/probe/check_wheel.py --probe <run>
```

构建与探针运行使用清理后的环境：移除 `PYTHONPATH`、`PYTHONHOME`、虚拟环境标记、校准资源覆盖与 pip 外部配置；禁用索引及缓存。探针 cwd 是独立临时目录，使用 `-I`。仅复制 `source-reports.json`、`oracle.json` 这两份冻结数据；不导入 `tests`，不读取工作树中的 Python 实现。逐一检查所有实际导入的 `tilesight_for_tilelang` 模块来自新 venv，并检查安装 distribution 的路径与唯一性。

## 本次正式结果

环境：Windows AMD64，Python 3.14.0，pip 25.2，setuptools 84.0.0，wheel 0.48.0；已有 pytest 9.1.1、build 1.6.0。未联网、未安装新构建依赖、未调用 GPU。新 venv 中不存在 `tilelang`、`tvm`、`torch` 或 `tilesight`。

本次保留目录：

```text
C:\Users\AG\AppData\Local\Temp\m6-qm6fh7nm
```

完整证据：该目录下 `result.json`；构建输入摘要：`build-input.json`；报告：`probe/reports/`。

| 项目 | 结果 |
| --- | --- |
| wheel | `wheels/tilesight_for_tilelang-0.3.0-py3-none-any.whl` |
| 字节数 | 1,029,090 |
| SHA-256 | `733d530955d737f52ee9206533032828c0596b71a16a4d345a2b3c8f090aecf4` |
| README SHA-256 | `3fefceb97995413c8c8a6e4dd583e0c808fa5ac85c8770b3e4b1bd3d160afd6a` |
| pyproject SHA-256 | `6b1c7dfb94a39c0d727c875bb28192267d0be125edc213b3e745f76969cc95c5` |
| 安装位置 | `<run>/venv/Lib/site-packages` |
| distribution | 唯一 `tilesight-for-tilelang`，版本保持 `0.3.0` |
| README metadata | 规范化文本换行后与本次 README 完全一致 |

验收实际运行 8 条子进程命令，退出码依次为 `0, 0, 0, 0, 0, 0, 2, 2`。

- canonical `contracts`、`model`、`report`、`runtime` 模块均可从安装包导入；`models`、`public_contracts`、`vnext_codec`、`semantic_callees`、`source_profile`、`report_html` 的兼容 alias 仍是对应 canonical 模块同一对象。另检查 `vnext_schema.AnalysisPlanBundle`、`report_view.ReportViewModel` 的类型同一性。
- 纯 contracts/runtime/report 冷导入，以及完整数据报告构建，均未加载 `model` 或 `tools`。后续才单独验证 model 和旧兼容入口。
- `complete`、`selected_worst`、`semantic_incomplete`、`unsupported`、`failed` 五份冻结报告实际生成 **5 HTML、51 CSV**。每份 payload、共享 view、HTML 字节与每个 CSV 字节的 SHA-256 均等于冻结 oracle；不是只比较文件数。
- 安装后 `venv/share/tilesight-for-tilelang/calibration_packs` 有原有 3 份 manifest；默认 registry 解析的 `h200-sm90a-1500mhz-v3` 来自该安装目录，而不是源码目录。registry 原本只消费兼容 schema 的 pack，未改变筛选规则。
- 独立构造一个纯 JSON identity/request，`NotImplementedRuntime.run()` 明确返回 `not_run`，没有 statistics/session；共享报告的 samples/statistics 行为空，另生成 `runtime-not-run.html`。不把未运行伪装成零耗时。
- 安装后的 `tilesight-tilelang --help`、`tilesight-tilelang-source --help` 均退出 0。
- source CLI 加载仅含 `import tilelang` 的临时源码时，生成 `status=failed`、`SOURCE_PROFILE_FAILED` JSON 并退出 2；错误明确是缺少 `tilelang`，kernel 函数未执行。
- 同一 CLI 传 `--input-values []`，生成 `status=failed`、`SOURCE_INPUT_INVALID` JSON 并退出 2，保留输入错误优先级。

全部单项摘要与完整命令参数保存在 `result.json`。wheel SHA 是本次产物标识，不承诺不同构建时间生成字节相同的 ZIP。

## 脚本调试记录与范围

正式通过前保留了两次非产品失败：

1. `tilesight-refactor-m6-wheel-_8qko8kt/result.json`：默认临时目录名称过长，setuptools 在 Windows 复制 wheel 的嵌套 calibration 数据路径时失败。改为普通短目录名 `m6-*` 和 `s` 后构建成功；未更改平台权限、长路径设置或删除限制。
2. `m6-zi19yvgy/result.json`：构建成功，探针前的 README 比较因 email METADATA 使用 CRLF 而误报。检查确认仅换行不同，脚本按文本规范化 CRLF 后再比较；不是接受陈旧内容。

这两次目录同样位于 `C:\Users\AG\AppData\Local\Temp`，未删除。最终通过轮次使用上述新的 `m6-qm6fh7nm`，不是覆盖失败证据。

没有运行全仓测试、GQA 大图或真实 kernel；没有重录任何冻结数据。产品声明的 Python >=3.10 不等于本次已验收所有 Python 版本：本脚本本次在 Python 3.14 执行，使用标准库 `tomllib`，因此验收脚本宿主需 Python >=3.11。
