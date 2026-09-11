# M4 report validation separation

Baseline: `7df87e51`, following independently reviewed M3.
This is the validation worker's bounded implementation; the parent task owns
the report package migration, global frozen-oracle gates, and M4 review.

## Implemented files and APIs

- `contracts/results/legacy.py` contains the previous complete public-contract
  facade, with only its relative imports made canonical. Root
  `public_contracts.py` is a `sys.modules` alias to this module. All imported
  public/private names, `__all__`, and reflection namespaces remain available.
- `contracts/results/validation.py` owns all report canonicalization, trusted
  container checks, type reflection, field decoders, numeric checks and shared
  envelope/embedded-shape/tail validation. Its report APIs are
  `require_structural_report_payload(value)` and `require_structural_report(value)`.
  These enforce report structure without decoding embedded model artifacts.
- `model/validation/profile.py` retains the strict `require_valid_report_payload`
  and `require_valid_report` entrypoints, their signatures, error wrappers and
  return values. It imports the shared structural checks and inserts the two
  original model-decoder blocks in their original order.
- Root `report_validation.py` was not changed; it continues aliasing the strict
  model validator. The three standalone numeric/model-performance validation
  functions are pure and now have one definition in contracts, re-exported by
  the model module as the same function objects.

The strict sequence is:

```text
envelope fields and derived status
  → semantic shape → semantic model decode
  → readiness shape → readiness model decode
  → numeric/model-report fields and cross-checks
```

The structural entrypoint runs the same envelope, shape and tail checks while
omitting the two model decoders. Shared shape helpers return whether their stage
requires decoding, so stage-activation rules are not duplicated in model.
Contracts does not call model through imports, callbacks or injected validators.

`tools/refactor/migrate_report_validation.py` reads fixed baseline source and
emits reviewable `apply_patch` chunks; it does not write files itself. The four
production files were applied in ten chunks. No report-package files, historical
fixtures, oracle snapshots or GPU paths were changed by this worker.

## Verification

```powershell
python -m pytest -q tests\test_refactor_report_validation.py tests\test_error_contracts.py tests\test_model_performance_report_contracts.py
```

Result: **28 passed, 14 subtests passed**.

The six new tests exercise cold structural imports, public-namespace/module
identity, shared standalone validator identity, strict rejection of a
structurally shaped but invalid embedded semantic artifact, semantic decode
before readiness shape, readiness decode before numeric-tail checks, and
envelope/shape rejection before decoder invocation.

Read-only checks against `git show 7df87e51` also established:

- All **24** unchanged pure helper and standalone function bodies are AST-equal.
- Extracted envelope, shape and tail field rules are AST-equal to their original
  statement segments. The two model `try`/`except` blocks are AST-equal.
- Executing the original profile module from Git in memory and comparing
  **11** valid/malformed payload cases gives identical strict return values or
  exception types, messages and boundaries. Cases include multiple simultaneous
  semantic/readiness/numeric errors, stale overall status, duplicate stages,
  unsupported schema, missing embedded shapes and non-finite input.
- The complete **46-type** reflected report registry is unchanged.
- Every former public-facade name is still present with the same imported object;
  the `__all__` sequence is unchanged. Root `public_contracts` and
  `contracts.results.legacy` are the same module, so `vars()` sees the full namespace.
- A fresh interpreter can import and execute structural report validation
  without loading model, report, root public-contract facade, TileLang, TVM or
  TileSight modules.

The original three strict-report entrypoint concerns are preserved: Python
reports must be exactly `AdapterProfileReport`, all payloads are canonicalized
before field validation, and embedded model failures retain the original
`adapter.report.validate` boundary and message prefixes. Baseline cache-evidence
failures and fixtures were not modified.
