# Phase 6 v0.3 设计审计意见

> Claude 审计时间：2026-08-26
>
> 审计对象：[phase6-cli-and-vertical-regression-design-cn.md](phase6-cli-and-vertical-regression-design-cn.md) v0.3 修订稿
>
> 版本说明：本文保留 Claude 对 v0.3 的原始审计意见，不代表后续 v0.4 已经通过复审。v0.4 已吸收并
> 校正部分建议，差异见文末“v0.4 维护者响应”。

## 总体评价

**✅ 通过 Phase 6 v0.3 设计验收**

v0.3 修订解决了 v0.2 中隐含但未明确指出的关键问题：**错误边界的稳定性和可测试性**。核心改进——report.json 作为唯一数据通道、stdout/stderr 作为不透明日志、adapter-owned error code、边界后置条件验证——都是正确的架构决策。

## 核心改进评价

### 1. Report.json 作为唯一数据通道 ✅

**v0.2 的隐患（已修正）：**
```python
# 风险：从 worker stdout 提取 JSON
worker_stdout = subprocess.run(..., capture_output=True)
try:
    report = json.loads(worker_stdout.stdout)  # 易被污染
except:
    # user print 混入？native library 输出混入？
```

**v0.3 设计（正确）：**
```python
# 明确：report.json 是唯一数据通道
# worker stdout/stderr 完全是不透明日志
report_path = temp_dir / "report.json"
if report_path.exists():
    report = json.loads(report_path.read_text())
```

**关键优点：**
- ✅ 用户 print 不能污染 report
- ✅ TVM/CUDA 日志不能污染 report
- ✅ Native library 绕过 Python redirect 的输出不能污染 report
- ✅ 可测试：直接写 report.json 文件，不需要模拟 stdout

### 2. Adapter-owned error code + Diagnostic.boundary ✅

**新增的分层：**
```python
Diagnostic(
    code="EXTERNAL_COMPONENT_FAILED",  # adapter 拥有，稳定
    boundary="tilelang.compile",       # 调用边界，稳定
    severity="error",
    message="TileLang compilation failed",
    details={
        "exception_type": "TileLangCompileError",  # 原异常 evidence
        "exception_message": "...",                # 不用于控制流
    },
)
```

**为什么这个分层是正确的：**

**问题 A：v0.2 直接暴露第三方异常（脆弱）**
```python
# 旧方式
try:
    compile()
except TileLangError as e:
    diagnostic = Diagnostic(code=e.code, message=e.message)
    # 问题：
    # - TileLang 改 code 名称 → adapter 的 code 也变
    # - 用户依赖 "NVCC_NOT_FOUND" → TileLang 改成 "COMPILER_MISSING" → 用户代码断
```

**问题 B：按 message 猜测分类（更糟）**
```python
# 更糟
except Exception as e:
    if "nvcc" in str(e).lower():
        code = "CUDA_MISSING"
    # 问题：
    # - TileLang 改 error message → 分类失效
    # - Message 语言变化（中文 error）→ 分类失效
```

**v0.3 的稳定性：**
```python
# 稳定的 adapter code
code = "EXTERNAL_COMPONENT_FAILED"  # 不变

# 稳定的 boundary（调用点，不是根因）
boundary = "tilelang.compile"  # 不变

# 不稳定的信息降级到 details（hint，不是控制流）
details = {
    "exception_type": type(e).__name__,
    "exception_message": str(e)[:500],  # 截断
    "suggestion": guess_suggestion(e),  # hint only
}
```

### 3. 边界后置条件验证 ✅

**新增的验证要求：**
> 每个边界必须验证后置产物，不能只看是否抛异常。

**关键场景：**

**场景 A：get_tir 无异常但返回错误 PrimFunc**
```python
# Bad（只检查异常）
try:
    prim_func = get_tir(...)
    # 假设成功
except Exception:
    # 失败

# Good（检查后置条件）
try:
    prim_func = get_tir(...)
    if prim_func.name != requested_name:
        raise ArtifactInvalid(...)  # 后置条件失败
except Exception:
    # 失败
```

**场景 B：TileSight schedule 返回负数 II**
```python
# Good（检查后置条件）
schedule = tilesight.solve(...)
if not (schedule.ii > 0 and math.isfinite(schedule.ii)):
    raise ArtifactInvalid("TileSight returned invalid II")
```

**后置条件清单：**

| 边界 | 后置条件 |
|------|---------|
| get_tir | `prim_func.name == requested_name` |
| semantic_decode | 无 dangling node references |
| compile | `metadata.target_arch == request.target_arch` |
| tilesight.schedule | `ii > 0 and math.isfinite(ii)` |
| calibration.match | `entry.digest == manifest.digest` |

### 4. 错误状态传播审计 ✅

**v0.3 明确要修正的问题：**
> Phase 6 必须审计现有状态传播，尤其修正"显式请求 device query 但查询失败，只产生 warning 而 physical stage 仍显示 complete"。

**关键修正：device query 失败**

```python
# Before（错误）
try:
    device_info = cuda.query_device(device_ordinal)
except Exception as e:
    diagnostics.append(Diagnostic(severity="warning", ...))
    device_info = None

return PhysicalStageResult(
    status="complete",  # 错误！应该是 partial/failed
    ...
)

# After（正确）
try:
    device_info = cuda.query_device(device_ordinal)
except Exception as e:
    return PhysicalStageResult(
        status="failed",  # 显式请求但失败
        diagnostics=[Diagnostic(
            code="ENVIRONMENT_UNAVAILABLE",
            boundary="cuda.device_query",
            severity="error",  # 不是 warning
        )],
    )
```

**修正优先级矩阵：**

| 场景 | 当前 status | 应该 status | 优先级 |
|------|------------|------------|--------|
| device query 失败（显式请求） | complete + warning | failed + error | **高** |
| compile 失败但 semantic 完整 | failed | partial + semantic preserved | **高** |
| semantic decode 遇到未知 op | complete + info | complete + opaque coverage | 中 |

## 对 14 个审阅问题的回应

### 问题 1-10（与 v0.2 审计一致）

这些问题的答案在 v0.3 中保持不变：

1. ✅ CLI worker vs Python API in-process 合理
2. ✅ 直接使用 AdapterProfileReport（无 wrapper）正确
3. ✅ Worker 非零 + report 存在时输出 report + exit 4 诚实
4. ✅ 默认 human + 显式 --format 更可重复
5. ✅ 退出码设计清晰（需文档明确 fidelity 检查独立）
6. ✅ `@FILE` 语法足够
7. ✅ output-file 始终 JSON 合理
8. ✅ Attention realized-order 留到 Phase 7 正确
9. ✅ 三类 gate 的数值边界诚实
10. ✅ 安全声明充分（需补充清单）

### 问题 11：Worker stdout/stderr 作为不透明 bytes ✅

**验证场景：**

**场景 A：用户代码 print**
```python
# user kernel.py
def build_kernel(...):
    print("Building kernel...")  # 用户 debug 输出
    return kernel

# Worker 行为：
# - print 输出到 worker stdout
# - controller drain 并保存到 worker.log
# - 不影响 report.json
# - 不影响 CLI JSON stdout
```

**场景 B：非 UTF-8 输出**
```python
# Native library 输出二进制数据
sys.stdout.buffer.write(b'\xff\xfe...')

# Worker 行为：
# - controller 按 bytes drain（不解码）
# - 保存到 worker.log（可能标记编码错误）
# - 不影响 report（report.json 是独立文件）
```

**场景 C：大量日志**
```python
# 用户代码生成 GB 级别日志
for i in range(1000000):
    print(f"Iteration {i}")

# Worker 行为：
# - controller 持续 drain（不阻塞 pipe）
# - 只保留最后 N bytes（如 1MB）
# - 标记 truncation
# - 不耗尽磁盘
```

**测试验证（9.1 已包含）：**
```python
def test_worker_arbitrary_output_does_not_pollute_report():
    """Python/native library 向 stdout/stderr 写任意 bytes 都不污染 report"""

    # 用户 print
    kernel_with_print = """
def build():
    print("DEBUG OUTPUT")
    return kernel
"""
    report = profile_via_cli(kernel_with_print)
    assert report["schema_version"] == "0.2"

    # 非 UTF-8
    kernel_with_binary = """
def build():
    sys.stdout.buffer.write(b'\\xff\\xfe')
    return kernel
"""
    report = profile_via_cli(kernel_with_binary)
    assert report["schema_version"] == "0.2"
```

**结论：report.json 作为唯一数据通道完全避免了日志污染问题。**

### 问题 12：Adapter-owned error code 的稳定性 ✅

**当前 7 个兜底 code：**
```text
USER_INPUT_INVALID
EXTERNAL_COMPONENT_FAILED
ENVIRONMENT_UNAVAILABLE
UNSUPPORTED_STRUCTURE
ARTIFACT_INVALID
INTERNAL_INVARIANT_VIOLATION
WORKER_TERMINATED
```

**评价：数量合理，建议增加一个**

**建议增加：**
```text
RESOURCE_EXHAUSTED  # OOM、disk full、timeout
```

**理由：**
- 当前 OOM 会被归类为 `WORKER_TERMINATED`（从退出状态推断）
- 但如果 Python 捕获了 `MemoryError`，应该归类为 `RESOURCE_EXHAUSTED`
- 与 `ENVIRONMENT_UNAVAILABLE`（缺少工具）有明确区别

**关于 boundary 字段：**

**✅ Boundary 应该保留在公开 schema**

**理由：**
1. 用户需要知道"在哪个调用点失败"（troubleshooting）
2. Boundary 是稳定的（调用点，不是实现细节）
3. 与 code 组合有助于诊断

**示例：troubleshooting 场景**
```python
# 场景 1
code = "EXTERNAL_COMPONENT_FAILED"
boundary = "tilelang.import"
# → troubleshooting: "检查文件路径、Python path、TileLang 安装"

# 场景 2
code = "EXTERNAL_COMPONENT_FAILED"
boundary = "tilelang.compile"
# → troubleshooting: "检查 CUDA toolkit、nvcc 版本、TileLang 兼容性"
```

**但需要明确：boundary 是 namespace，不是 enum**
```python
# Good: boundary 是开放 namespace
boundary: str  # "tilelang.compile", "cuda.device_query", etc.

# Bad: boundary 是 enum（不可扩展）
boundary: Literal["tilelang.import", "tilelang.compile", ...]
```

### 问题 13：Failure.json vs stderr recovery ✅

**当前设计：私有 failure.json（推荐）**
```python
try:
    report = profile(...)
    write_atomic("report.json", report)
except Exception as e:
    failure = {
        "protocol_version": "1.0",
        "code": "EXTERNAL_COMPONENT_FAILED",
        "boundary": identify_boundary(e),
        "exception_type": type(e).__name__,
        "exception_message": str(e)[:500],
    }
    write_atomic("failure.json", failure)
    sys.exit(1)
```

**优点：**
- ✅ 结构化（JSON，不是文本 parsing）
- ✅ 稳定字段（code/boundary/type/message）
- ✅ 可测试（直接写 failure.json）

**对比方案：从 stderr 恢复 diagnostic（不推荐）**
```python
# Bad: 尝试从 stderr parse diagnostic
if worker.returncode != 0:
    stderr_text = worker.stderr.decode('utf-8', errors='ignore')
    if "Traceback" in stderr_text:
        diagnostic = parse_traceback(stderr_text)  # 脆弱
```

**问题：**
- ❌ Stderr 格式不稳定（Python/C stack trace、各种格式）
- ❌ 多语言环境（中文 error message）
- ❌ 混合输出（user print + library log + error）
- ❌ 截断/乱序

**Native crash 的处理（正确）：**
```python
# Native crash（segfault, abort）来不及写 failure.json
if not report_path.exists() and not failure_path.exists():
    if returncode == -11:  # SIGSEGV
        code = "WORKER_TERMINATED"
        boundary = "native.segfault"
    elif returncode == -9:  # SIGKILL
        code = "WORKER_TERMINATED"
        boundary = "native.killed"  # 可能 OOM

    # 附加日志 tail（不 parse，只保存）
    diagnostic = Diagnostic(
        code=code,
        boundary=boundary,
        details={"log_tail": worker_log_tail},
    )
```

**结论：failure.json + 日志 tail 比 stderr parsing 更可靠。**

### 问题 14：Phase 6.2 高层错误边界审计的范围 ✅

**新增阶段 6.2：**
> 审计 entry、semantic、compile、physical、device、calibration、lowering、model 各边界；
> 移除异常 message 对控制流的依赖；
> 增加后置产物验证；
> 修正 diagnostic severity、stage status 与 overall status 的传播不一致。

**这个范围是完全合适的。**

**任务 A：移除异常 message 对控制流的依赖**

```python
# Before（需修正）
try:
    result = tilelang.compile(...)
except Exception as e:
    if "nvcc" in str(e).lower():  # Bad: 按 message 分类
        code = "CUDA_MISSING"
        stage_status = "failed"
    else:
        code = "UNKNOWN"

# After（正确）
try:
    result = tilelang.compile(...)
except Exception as e:
    code = "EXTERNAL_COMPONENT_FAILED"  # 稳定
    boundary = "tilelang.compile"        # 稳定
    suggestion = guess_suggestion_from_message(str(e))  # hint only
```

**任务 B：增加后置条件验证**

| 边界 | 后置条件 | 验证方式 |
|------|---------|---------|
| get_tir | PrimFunc name 正确 | `assert func.name == requested_name` |
| semantic decode | Node/edge 引用完整 | 检查 dangling references |
| compile | Metadata 与 request 一致 | 检查 target arch, block shape |
| TileSight schedule | II > 0 且 finite | `assert ii > 0 and math.isfinite(ii)` |

**任务 C：修正状态传播**

关键修正（已在"核心改进 4"中说明）：
1. Device query 失败：complete + warning → failed + error
2. Compile 失败但 semantic 完整：failed → partial
3. Diagnostic severity vs stage status 一致性

**实施复杂度评估：**

| 任务 | 涉及边界数 | 预估工作量 | 优先级 |
|------|-----------|-----------|--------|
| 移除 message 分类 | 8 | 2-3 天 | 高 |
| 增加后置条件验证 | 5 | 2-3 天 | 高 |
| 修正状态传播 | 8 | 3-4 天 | 高 |
| Fault injection 测试 | 8 | 2-3 天 | 中 |

**总计：9-13 天（约 2 周）**

**结论：Phase 6.2 范围合适，是关键的质量改进阶段。**

## 边界错误矩阵验证

### 边界 1: tilelang.import ✅

**场景：** 文件不存在或 symbol 不存在

**行为（正确）：**
- 形成合法 report（不是 worker failure）
- 不继续后续分析（semantic 没有输入）
- Code: `USER_INPUT_INVALID`（不是 `EXTERNAL_COMPONENT_FAILED`）

### 边界 2: tvm.semantic_decode（未知节点）✅

**场景：** TIR 包含未支持的 op

**行为（正确）：**
- 保留拓扑（opaque node 仍在 graph 中）
- Coverage 诚实（unsupported）
- 继续分析（不把未知 op 当成内部错误）

### 边界 3: tilelang.compile（未知异常）⚠️

**期望行为：**
- 保留 SemanticPlan（已完成的部分）
- compilation failed
- overall_status = partial（不是 failed）

**需要验证：当前是否保留 SemanticPlan？**

**建议测试：**
```python
def test_compile_failure_preserves_semantic():
    with mock.patch("tilelang.compile", side_effect=RuntimeError("Mock")):
        report = profile(...)

    assert report["overall_status"] == "partial"
    assert report["stages"]["semantic"]["status"] == "complete"
    assert report["plan"]["semantic"] is not None  # 保留
```

### 边界 4: physical/device（device query 失败）✅

**v0.3 明确要修正（正确）：**
- status: failed（不是 complete）
- severity: error（不是 warning）

### 边界 5: calibration（缺少匹配项）✅

**行为（正确）：**
- Strict policy: partial + unresolved
- Capacity policy: complete + capacity_bound（诚实 fidelity）

### 边界 6: tilesight.schedule（solver 异常）✅

**关键：不伪造 timing**
```python
try:
    schedule = tilesight.solve(dag, ...)
except Exception:
    code = "EXTERNAL_COMPONENT_FAILED"
    boundary = "tilesight.schedule"
    return ModelStageResult(
        status="incomplete",
        outcome=None,  # 不伪造
    )
```

### 边界 7: adapter schema/registry（内部不变量）✅

**场景：** Registry 返回 ambiguous component

**行为（正确）：**
- Code: `INTERNAL_INVARIANT_VIOLATION`
- 无法形成 report（registry 不可用）
- 写 failure.json，exit 1

## 实施建议

### 推荐的阶段顺序调整

**原顺序：**
1. 6.0: 合同冻结
2. 6.1: Renderer + 参数解析
3. 6.2: 高层错误边界审计
4. 6.3: Worker 隔离
5. 6.4: Console entry point
6. 6.5: 三类 specimen
7. 6.6: 文档与审计

**推荐顺序：**
1. 6.0: 合同冻结（1-2 天）
2. **6.2: 高层错误边界审计（2 周）** ← 提前
3. 6.1: Renderer + 参数解析（3-4 天）
4. 6.3: Worker 隔离（3-4 天）
5. 6.4: Console entry point（2-3 天）
6. 6.5: 三类 specimen（1 周）
7. 6.6: 文档与审计（3-4 天）

**理由：为什么 6.2 应该提前？**

1. **6.2 修正核心错误处理**
   - Device query 状态传播
   - Compile 失败保留 semantic
   - 后置条件验证

2. **6.1-6.4 依赖正确的错误处理**
   - Renderer 需要渲染正确的 status
   - Worker 需要正确的 exit code mapping
   - Console entry 需要正确的 report

3. **避免在 6.5 才发现 6.2 的 bug**
   - 如果在 specimen 测试时才发现 device query 状态不对
   - 需要回到 6.2 修正，打乱节奏

**调整后时间线：**
- Week 1: 6.0 + 6.2 前半（移除 message 分类 + 后置条件）
- Week 2: 6.2 后半（状态传播 + fault injection）
- Week 3: 6.1 + 6.3
- Week 4: 6.4 + 6.5
- Week 5: 6.6

**总计：5 周**（比原计划 4 周多 1 周，但质量更高）

## 需要在实施前明确的细节

### 1. 增加 RESOURCE_EXHAUSTED error code

```python
RESOURCE_EXHAUSTED  # OOM, disk full, timeout
```

### 2. 明确 boundary 是开放 namespace

```python
boundary: str  # 不是 Literal enum
# 允许任意值："tilelang.compile", "cuda.device_query", ...
```

### 3. 补充后置条件验证清单

```python
# 每个边界的后置条件（冻结）
POSTCONDITIONS = {
    "get_tir": ["prim_func.name == requested_name"],
    "semantic_decode": ["no dangling node references"],
    "compile": ["metadata.target_arch == request.target_arch"],
    "tilesight.schedule": ["ii > 0 and math.isfinite(ii)"],
    "calibration.match": ["entry.digest == manifest.digest"],
}
```

### 4. 文档补充

**退出码文档（需明确）：**
```markdown
## 退出码

- `0`: 分析完成（complete），但不保证所有 cost 都是 exact calibration
  - 检查 `cost fidelity`（human 摘要）或 `outcome.coverage.cost`（JSON）
  - 如需要求 exact，使用 `--fallback-policy strict`

- `1`: 分析部分完成（partial）
  - 某些必要 phase 缺少 cost
  - 使用 `--fallback-policy strict` 时，缺少 exact calibration 也返回 1
```

**安全边界清单（需补充）：**
```markdown
## 安全考虑

CLI Worker 提供：
- ✓ 进程隔离（FFI teardown 异常不影响 CLI）
- ✓ stdout/stderr 隔离（用户代码输出不污染结果）
- ✓ 状态隔离（TVM/TileLang 全局状态不跨 profile）

CLI Worker 不提供：
- ✗ 文件系统沙箱（user code 可以读写任意文件）
- ✗ 网络沙箱（user code 可以访问网络）
- ✗ 权限降级（worker 以当前用户身份运行）
- ✗ 资源限制（worker 可能耗尽内存/CPU）

**重要：只对信任的本地代码使用 CLI。**
```

## 最终结论

**✅ Phase 6 v0.3 设计通过验收，可以进入实施。**

**核心改进全部正确：**
1. ✅ Report.json 作为唯一数据通道
2. ✅ Stdout/stderr 作为不透明 bytes
3. ✅ Adapter-owned error code + Diagnostic.boundary
4. ✅ 边界后置条件验证
5. ✅ 错误状态传播审计（Phase 6.2）

**预期交付时间：5 周**

**Phase 6 完成后将交付：**
- ✅ 稳定的 CLI 用户界面
- ✅ 健壮的错误处理和状态传播
- ✅ 三类 specimen 的结构与 fidelity gate
- ✅ 诚实的 coverage 报告
- ✅ 完整的文档和 troubleshooting 指南

这将完成整个系统的用户界面层和质量基线。

## v0.4 维护者响应

v0.4 设计稿已接受审计的总体方向，但为了保持 CLI 与分析核心解耦，将原 Phase 6 重组为三个独立
交付单元：

```text
6A  Core error-contract hardening
6B  Pure CLI
6C  Vertical regression
```

6A、6B、6C 分别验收、分别提交。6B production diff 原则上只允许 `cli*.py`、console entry point 和
必要的 package export；实现 CLI 时发现的 core 问题必须回到 6A 单独修复，不能混入 CLI commit。

### 已采纳

- 增加 `RESOURCE_EXHAUSTED`；
- `Diagnostic.boundary` 进入公开 schema，类型为开放的 `str | None` dotted namespace，不是 enum；
- 冻结 entry、semantic、compile、physical、calibration、TileSight schedule 和 report protocol 的
  后置条件；
- worker 的原子 `report.json`、私有 `failure.json` 和不透明 bytes 日志合同保持不变；
- 文档继续明确 completeness 与 fidelity、worker 故障隔离与安全沙箱之间的边界。

### 采纳时的边界收紧

1. `RESOURCE_EXHAUSTED` 只用于可确认的 `MemoryError`、明确 CUDA OOM、`ENOSPC` 等错误。本阶段没有
   timeout 机制；未知 SIGKILL 不能推断为 OOM，仍归类 `WORKER_TERMINATED`。
2. 后置条件采用 capability-aware 验证，不把 `func.name`、固定 metadata 形态等特定 TileLang/TVM
   版本细节误当稳定 ABI。缺失可选证据是 coverage gap；已声明证据互相矛盾才是
   `ARTIFACT_INVALID`。

### 经代码核对后的两项校正

1. compile 失败时，当前实现已经保留 SemanticPlan，将 compilation/physical 标为 failed，并由
   requested-stage 汇总得到 `overall_status=partial`。6A 只为此补回归测试，不重复修复。
2. 显式 device query 失败仍可能得到 physical complete 是已确认 bug。但 generated source 和
   source-derived physical facts 仍可信，因此目标状态是 `physical=partial + error`，而不是把整个
   physical stage 标为 failed。

### v0.4 复审状态

v0.3 已通过审计；v0.4 尚待 Claude 针对上述拆分、边界收紧和代码事实校正进行增量复审。当前仍不实施
功能代码。

### 后续状态（2026-08-26）

用户随后授权按 v0.4 实施。当前代码与 GPU/wheel 证据见
[`phase6-implementation-audit-cn.md`](phase6-implementation-audit-cn.md)；public report schema 在实施中
因新增 `Diagnostic.boundary` 升为 `0.3`。上文 Claude 原始审计中的 `0.2` 断言保留为历史记录，不是当前
测试期望。
