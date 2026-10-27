# Participant Domain Migration Audit

## Scope and status

This read-only investigation examines participant information from structural
analysis through branch selection, P1 and P2 at commit `4521977`. It follows the
ArgMax/ArgMin shuffle findings in the [P2 Serial validation](p2-serial-semantics-plan.md).
No production implementation was changed during this audit.

The defect is a capability migration gap, not a misplaced reference to an
already-correct range. Structural analysis retains the condition but fails to
refine some participant domains. P2 receives that incomplete result. Existing
acceptance checks did not establish equivalence with the older range evaluator.

## Information flow and failure location

| Stage | Current behavior | Finding |
| --- | --- | --- |
| Structural context | `context_traversal.py` calls `dependencies/domains.py::partition` | Uses refined domains only when partitioning completes; otherwise retains the parent range and predicate |
| Domain partition | `_atom` handles simplified variable/constant comparisons and Boolean combinations | Does not invert `tx // 32 == 0`; simplification already handles some affine expressions |
| Issuer binding | `issuers.py` binds identity, ancestry and context references | `bound` does not establish exact thread membership |
| Branch selection / P1 | Preserve participant branches and contexts | Retaining the branch is correct; it does not repair an incomplete range |
| P2 participant projection | `pipeline_participants.py::participant_domain` reads context bounds and tests predicates | Produces `[0,256)` with `definite=False` for warp-zero operations |
| Collective / protocol consumers | Inspect participant domains for lane coverage and synchronization | Shuffle cannot establish the warp-zero domain; named-barrier access matching also requires exact access participation |
| Structural report | Reports syntax/context issues and retained coverage | Partition failure reasons are not propagated by this branch path; `complete` can coexist with unresolved membership |

The last distinction must be explicit in the report. Structural retention,
issuer identity binding and exact participant membership are separate properties.
Failure to resolve membership must not become another kernel-wide rejection.

## Native capability matrix

Sixteen synthetic cases were evaluated using actual TileLang TIR and the current
structure → branch selection → P1 → P2 path. All probes completed. Historical
comparisons invoke the retained `_Walker._predicated` helper in isolation, not a
second production path or a complete historical kernel execution.

| Predicate or context | Current result | Historical comparison / interpretation |
| --- | --- | --- |
| `tx < 32`, `tx == 0` | Exact partition | Preserved capability |
| `tx // 32 == 0` | Parent range plus predicate | Old helper selects `[0,32)` and its complement |
| Alias `warp = tx // 32` | Alias resolves; quotient range remains unresolved | Compared old helper on resolved expression; alias lookup is not the failure |
| Quotient inside `tx < 64` | Parent subset `[0,64)` retained for both inner arms | Old helper selects `[0,32)` and `[32,64)` |
| Cast followed by quotient | Unrefined range | Old helper resolves this fixture |
| `tx % 32 == 0`, no else | Unrefined range | Old helper selects eight threads with stride 32 |
| Same modulo with else | Both arms unrefined | Old helper also fails on the nonuniform complement; not a demonstrated full-case regression |
| `tx * 2 < 64` | Simplifies to an exact partition | Not all arithmetic predicates are unsupported |
| `(tx & 31) == 0` | Unrefined range | Old helper also fails; no migration regression established |
| `tx < 16 or tx >= 240` | Exact disjoint domains | New implementation is stronger; old helper rejects nonuniform spacing |
| `tx < 256 - (1 << k)` | Symbolic predicate and possible range retained | Requires parameterized participation or an appropriate conservative consumer |
| `tx < flag[0]`, no supplied content | Unresolved participation retained | Must not invent a fixed thread set |
| Same input with content and view supplied | Exact `[0,32)` partition | Supplied-input resolution remains functional |
| `tx + 32 * ty < 48` | Unrefined multidimensional box | Current gap; historical equivalence not tested |
| `tx < 0` | Inactive arm removed from P2 | Empty-domain handling works |

The supplied-input probe requires both `contents` and `content_views`, as in the
existing query tests. An initial incomplete probe omitted the view registration;
that fixture error is excluded from the product findings.

Local scalar stores remain four bytes per scalar invocation in these probes.
This checks local quantity basis only, not aggregate workload or kernel latency.

## Real-case consequences

ArgMax and ArgMin each retain two warp-zero shuffle findings. Masks, width and
selector bounds are available. The missing fact is the thread subset, so adding
another shuffle whitelist or weakening lane validation would address the wrong
layer. Other consumers of participant domains include issue ordering and private
storage ownership; validation must cover those consumers as well.

TopK selector has a distinct issue. Its conditional accesses have a known possible
envelope within a 256-thread named barrier. The barrier itself has exact identity
and participation. `pipeline_protocols.py::participates` nevertheless rejects an
access when its domain is not definite. The scan records 16 findings across 12
unique operation endpoints. Conservative whole-endpoint ordering may use a
reliable contained may-access envelope without asserting that every thread
actually accesses memory. Conditional writes must remain conditional for memory
coverage, and workload counts must not become exact as a side effect.

## Why existing validation missed the migration gap

The direct-comparison domain implementation is present from `1ce83d8`.
The test migration in `820d8d2` moved interval and nested-domain tests to the
recursive entry, but explicitly retained a positive stride-selection obligation
on the legacy walker. `tests/test_thread_domains.py` still invokes that walker
for `test_element_predicate_intersects_existing_selection_and_actor`.

Issuer tests primarily check identities and context references. Passing those
tests does not establish the exact participating lanes. The frozen P2 scan
compares against `33bbd72`, which already has the quotient limitation. Its
no-regression result remains valid for that baseline, but cannot establish
preservation of the older evaluator's capability. Likewise, unchanged model
outputs from the existing example path do not validate every new P2 contract.

## Repair boundary and acceptance obligations

1. Complete participant-domain resolution at the structural context boundary.
   Preserve the current Boolean-union support. Resolve aliases through the
   existing expression system; do not add a separate resolver in P2. Support
   finite thread-domain evaluation where appropriate, with exact representation
   of noncontiguous sets and complements. Keep unresolved loop-dependent domains
   symbolic rather than assigning the pipeline variable an arbitrary value.
2. Make membership precision explicit in the output/report: exact set, reliable
   possible envelope, or unavailable domain, with residual predicate and reason.
   Do not overload issuer identity status. Review bounded evaluation cost and
   multi-axis representation before implementation.
3. Make P2 consumers distinguish their actual requirements. Collective lane and
   barrier-count checks require the relevant precise facts. Ordinary accesses
   may use documented conservative ordering against an exact barrier. A possible
   envelope must never silently become a must-write set or exact workload count.
4. Migrate positive capability tests to the public staged path. Assert actual
   membership at structure, selected structure, P1 and P2, not just successful
   completion. Use independently specified expected sets; the old evaluator is
   audit evidence, not the permanent test oracle.
5. After design review and implementation, run the matrix, ArgMax/ArgMin and
   TopK selector, then the four primary examples and a frozen full scan. Review
   domain precision, assumptions and relation changes together. Commit only
   after code review and this acceptance; do not fix new scan findings in place.

This plan does not restore the old parser, broaden WS scope, or claim all
parameterized participant expressions can be resolved. P1-instance bindings
versus participant projection, aggregate workload, and multidimensional CUDA
lane numbering need explicit regression coverage during implementation; this
audit does not claim full validation of those paths.

## Reproducible evidence

Native artifacts are retained under
`/data/home/ang.gao/development/p2-five-20261027-r2/`:

- `participant-capability-audit.py`: read-only probe source.
- `participant-capability-audit.json`: all 16 case results, including propagated
  domains, issuer states, local work quantities and targeted historical results.
- `participant-capability-audit.log`: native execution output.
- `scan/`: frozen real-case reports used for the ArgMax/ArgMin and TopK findings.

Probe SHA-256:
`6ea492a5dc5cc094643a74930612e96ab10ac5880bb208e60de0bdc7be97f772`.
Run from the frozen `repo/` with its existing TileLang activation and
`PYTHONPATH=$PWD/src:$PWD:$PWD/tests`, using
`python ../participant-capability-audit.py ../participant-capability-audit.json`.
No GPU execution is required by this probe.
