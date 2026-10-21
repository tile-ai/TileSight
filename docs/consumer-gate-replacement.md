# Consumer Gates: Replacing Legacy Global Admission

Date: 2026-10-21. Source checkpoint: `ea43e70` plus reviewed B1/report changes.

## Decision and bounded implementation

Define new gates from the actual inputs of target construction and analysis,
not from legacy refusal codes or the absence of diagnostic gaps. Unknown source
semantics remain reportable limitations; recovery and rollback are out of scope.

Use one small `consumer_inputs` module for model/joint input availability and
source-coverage reporting. It replaces the former status/interruption gates;
there is no legacy-mode selector or generic requirements engine. The constructor
records a source location and reason only when an actual required target input
is missing. Diagnostic lists do not decide eligibility.

1. Neutral construction requires represented active structure/operations and
   launch axes. Lowering records absent inputs at the point it cannot construct
   them. Diagnostic-only metadata does not block construction. If a required
   input is absent, retain the lowering result but return no neutral Program;
   never flatten an unrepresented branch into an executable sequence.
2. Target emission retains the actual official Program even if a source effect
   has no corresponding coverage. Finish operand/ordinary attribution instead
   of raising a global SOURCE_EFFECT exception. Record individual effect inputs
   and barrier handoff representation. Identity corruption remains an internal
   error. Unconsumed source effects do not themselves block scheduling. A real
   official Program with the analyzer's required inputs may be evaluated with
   an explicit `source_semantics_complete=false` result qualification.
3. Public builder/joint entry consumes actual neutral/emitted objects, backend
   and estimate inputs. It does not read profile.status, progress.interruption
   or gap-list emptiness as eligibility. A missing executable object is distinct
   from a diagnostic checkpoint. No backend call occurs without required inputs.
   Coverage limitations qualify the estimate, rather than reject that object.
   Coverage is three-state: complete, incomplete, or not assessed. Neutral-only
   and detached emitted-only objects cannot certify complete source coverage.
   Both incomplete and unassessed estimates carry visible report qualification.
4. Ordinary projection attempts each already derived relationship, including
   relationships in incomplete cells. Existing endpoint/order/distance checks
   remain local consumers, not whole-cell admission. Preserve each unresolved
   record; this does not add missing state-relation analysis or a new scheduler.

## Retirement in this slice

Delete the all-gaps prepare veto, pending-effect exception gate and its obsolete
admission helper, progress-interruption builder gate, status/interruption joint
gate, and incomplete-cell projection skip. Replace their tests with actual
object/consumption assertions. Do not retain an old-mode selector.

Source vocabulary exceptions and legacy carried/SSA transformations are **not**
silently deleted: they still implement extraction or target transformation.
Their missing capabilities remain documented gaps, rather than new input-rule
strings copied from old Refusal codes. This slice does not claim all legacy
semantic implementation has been retired, nor that unknown operations are now
interpreted. It replaces the global admission entry chain as one change.

## Validation and review

- Report-only gap: actual Program/analysis still available.
- Unrepresented active structure/operation: no fabricated Program; facts remain.
- Unconsumed effect with a schedulable official object: emitted and remaining
  attribution survive, backend runs, the qualified estimate explicitly does not
  claim complete source semantics, and missing coverage is visible in reports.
- Actual analyzer input missing: no estimate, backend not called; retained facts
  and the missing input remain reportable.
- Known relationship next to unresolved state is still projected if its actual
  endpoints, order and coordinates are available.
- Diagnostic interruption alone does not reject a real executable object;
  detached diagnostics alone do not enable model/joint analysis.
- WS one-loop-per-role and matching-trip boundary unchanged.
- Four primary examples preserve work, relations, timing and report generation.
- Compare with the clean checkpoint: 2013 passed / 18 failed / 2 skipped, 4573.08s.
  Existing failures are not attributed to this change without comparison.

Independent design review precedes implementation, then independent code review
and native targeted/example regressions. Broader full-suite acceptance is tracked
separately; deleting old assertions does not itself establish increased coverage.

## Implementation and review record

The new entry contract is implemented in `consumer_inputs.py`. Model and joint
consumers share it; CLI and example joint entry points no longer decide admission
from a status string. No old-mode option is retained.

| Retired admission | Replacement |
| --- | --- |
| Any recursive projection gap rejects the Program | Concrete missing constructor input returns no Program; gaps qualify output |
| Pending effect coverage raises a global exception | Coverage is retained after actual target emission and reported |
| Historical interruption/status rejects builder or joint analysis | Actual neutral/emitted objects and required backend/capture/estimate inputs |
| An incomplete ordinary cell loses all its relations | Each available relation is checked against its own actual target endpoints |

Internal event/product identity violations remain implementation errors. This
does not classify a user's kernel as invalid or introduce a new semantic gate.

JSON, HTML, CSV and Perfetto retain source limitations. Unassessed coverage also
qualifies an available estimate. Example and catalog summaries preserve these
fields; catalog CSV writes `not_assessed` rather than silently treating null as
complete or incomplete. `status=complete` denotes completion of analysis of the
represented Program, not a guarantee of complete source-semantic coverage.

The independent design and core code reviews passed. A separate output review
identified and corrected loss of qualification in catalog stdout/CSV. Native
regression results are recorded below; local dependency skips are not treated as
native acceptance.

### Verification, 2026-10-21

- Native final core/report candidate: **148 passed, 2 skipped**, 402.58 seconds,
  exit code 0. Checkout: `/tmp/consumer-gate-r2.DIPbQt` on `tileops-jp`;
  `results/gate-tests.log` and `results/gate-tests.xml` contain the terminal results.
  The archive SHA-256 is
  `50a08f40bf24e7716ea5aa667055103db97eff132aa7d29219bd9ba19c0820d0`.
- The native selection includes four primary examples through public entry,
  comparison of work/protocol digests and timing with the frozen reference,
  JSON/HTML/CSV/Perfetto bundle generation, real ordinary projection, missing
  constructor inputs, and qualified analysis with unconsumed effects.
- Both skipped tests require adoption of an NCU observation compiled by a
  different TileLang version. Association checks are preserved; this round does
  not claim successful reuse of that incompatible observation or collect new NCU
  data. Joint input selection and mismatch behavior are tested separately.
- Final example/catalog output overlay: **31 passed**, no skips, exit code 0,
  `/tmp/consumer-output.c8fE5r/results/output-tests.xml`. This selection overlaps
  the previous selection and must not be added to it as a unique test count.
  Overlay archive SHA-256:
  `275662fc22cc693f33b732e6b2e5cf56b0a3a540bd6df55bf771760487a87113`.
- Local broad selection: **331 passed, 777 skipped** (TileLang/TileSight absent).
  Four files belonging to the separately paused protocol-test migration were
  excluded. This is not a full-suite or full-catalog acceptance claim.
- Independent core and output reviews: **PASS**. No whole-catalog coverage gain
  is asserted from these targeted tests. Remaining semantic parser limitations
  stay in the gap ledger rather than becoming new global admission conditions.
