# Addressed TMA Transactions and Tile Handoff

Baseline: `23af312`. Status: Slices A, B1 and B2 implemented, independently
reviewed and validated. Completion observation and C require subsequent
detailed plan reviews.
The two mandatory plan refinements were incorporated before implementation.
This continues D3 of `middle-ir-async-handoff-plan.md`.

## 1. Objective and boundaries

Connect the existing original copy owners and synchronization facts to addressed
barrier generations, then expose completion and source-lifetime relations for
tile handoff. Reuse the recursive tree, execution domains, slot visits,
occurrence arithmetic and established memory progression. Do not introduce a
second parser, a global event simulation, or dynamic iteration enumeration.

Three quantities remain distinct:

- Arrival contributions establish the barrier's arrival obligation.
- Expected transaction bytes and completed payload establish its transaction
  obligation.
- A returning wait observes completion of its associated generation.

Equal byte totals alone establish neither progress nor a returning wait.
Neither a source-order cursor nor parity alone identifies a hardware generation.
Existing local interpretation gaps remain visible; they do not reject the
whole kernel or remove otherwise interpreted data relationships.

## 2. Source evidence

The pinned TileLang 0.1.12 sources were re-read over SSH for this plan:

- `src/cuda/op/copy.cc:48-92`: transaction bytes are
  `ceil(elements * payload_bits / 8)`. Unpacked FP4 uses a four-bit payload,
  rather than its eight-bit shared allocation slot.
- `copy.cc:1815-1823,2039-2049`: tensor-map box size multiplied by the residual
  iteration count determines the transaction element count. For the regular
  tensor-copy path this recovers the logical shared tile cardinality; physical
  allocation span and padding are not the payload.
- `copy.cc:2050-2105`: the implicit expect, copy and optional arrival share the
  elected issuer condition. Cluster barriers have separate rank and byte
  handling; they must not silently inherit the single-CTA formula.
- `tilelang/language/builtin.py:517-530`,
  `src/cuda/codegen/codegen_cuda.cc:2486-2494` and
  `src/tl_templates/cuda/barrier.h:104-118`: an explicit expect becomes an
  expect instruction without an implicit elected-issuer wrapper. Its original
  execution domain matters. Arrive-and-expect has separate byte and arrival
  effects.

This establishes the arithmetic and source execution rules, not that every
middle-IR TMA-intent call necessarily survives all later lowering decisions.
Keep the mechanism's evidence level unchanged. Do not claim physical-device
confirmation or solve layout-dependent fallback selection in this stage.

## 3. Ordered implementation slices

### A. Original transaction identity and payload facts

Implement this slice first, with independent code review and a regression
checkpoint before attempting generation closure.

Input: the existing `SyncInventory` and its original `OperationOwner` inventory.
No new tree traversal is required.

Central contracts in `semantics/contracts.py` should retain:

- An original copy-transaction family: source, original domain and owner,
  implicit expect effect, transaction-complete effect, addressed identity/slot,
  original payload regions, issuer rule/count, per-issuer payload and aggregate
  bytes per dynamic source occurrence.
- An explicit byte-obligation family: original effect/domain, address,
  original byte operand, bytes per execution and execution multiplicity.
- An interpretation result retaining the input inventories, records and local
  diagnostics. Uninterpreted records remain present with unknown fields, not
  zero-valued bytes.

Pair implicit expect and complete effects using the original owner, source and
domain identity. Check their original address, payload and issuer semantics
agree. Their different effect indices do not make two copies; conversely,
sharing an address or generation does not merge distinct copy owners.
Retain temporal coordinates symbolically. Never multiply bytes by loop count
at this per-occurrence stage.

Reuse `sync_arithmetic.contribution()` for implicit issuer cardinality. It
counts the original elected active set, not participant reference cells.
Explicit expect uses its own effective execution domain and byte-add semantics;
do not pass its current `contribution="none"` through that helper and treat an
unknown count as one. Resolve the original operand with the existing checked
expression context. Constant per-thread operands may use effective thread
cardinality; thread-dependent amounts require an interpreted weighted sum or
remain a local gap. Preserve original scalar/element loop coordinates rather
than counting an execution twice.

Decode existing captured tile regions through the existing region contract.
First validate original region operands, including extents, load indices,
offsets and predicates, with the existing checked expression context. Captured
or simplified regions alone are not finite-width safety evidence. Do not
instantiate the old Walker to decode a leaf.
Use logical shared-region extents, not the entire buffer allocation. Apply
the pinned payload-bit conversion, checking intermediate widths and retaining
context-dependent expressions. Reuse existing access facts where possible.
For cluster/multicast, nonregular transfer forms or unknown payload conversion,
retain the transaction and its local gap; do not substitute an allocation size.

For both implicit and explicit expectations, multiplication by issuer count is
valid only when the per-issuer amount is uniform over the actual execution
domain. Otherwise retain the amount expression, unknown aggregate and local
diagnostic. Weighted sums are outside Slice A. Tests include narrowing overflow
hidden by cancellation and unsafe original indices in otherwise known loads.

This slice does not assign a transaction generation, validate a complete
protocol, add workload, emit dependency edges or alter timing.

### B. Transaction-to-generation relations

The detailed B1 plan and validation are in
`middle-ir-transaction-generation-plan.md`. B2's whole-source association
and relational byte obligations are in
`middle-ir-transaction-obligations-plan.md`. Neither record claims physical
completion or a returning wait solely from equal byte amounts.

Prepare a further detailed plan using the output of A before implementing B.
Required constraints for that plan:

- Address includes allocation identity, slot and initialization epoch.
- Reuse `MemoryGenerations` established wait assignments and progression.
  `CohortAttachment.relation` is only a candidate attachment: its current
  local arrival rank is not a transaction generation certificate.
- Locate expect/copy within the established publication and release boundaries
  using original source order and shared occurrence inverses. Preserve
  conditional domains and source/target temporal-coordinate equations.
- An expect after a participant's arrival can still concern the current
  generation while other arrivals or transactions remain pending. Do not
  increment its generation merely because that participant's cursor advanced.
- Group distinct copy obligations only after their addressed generation
  relation is established. Keep source identities inside the grouped sum.
- An explicit expect is an additional byte-add instruction, not an annotation
  overriding the implicit expect. Do not pair arbitrary explicit expects and
  copies merely because byte counts match.
- Propagate inventory, candidate, ordinal and progression diagnostics, not only
  the outer `MemoryGenerations.gaps`.

Known transaction relations are incremental outputs; incomplete attachment
does not erase an existing data dependency. No global completeness flag.

### C. Addressed handoff and reuse

After B review, connect established observations to existing region-version
relations and original tile endpoints. Separate:

- TMA load destination availability after transaction completion.
- WGMMA operation completion from the reviewed owner requirements.
- Shared source lifetime ending before a slot is reused.
- TMA store source-read completion versus destination-write completion.

Reuse existing regional RAW/WAR/WAW and source coordinates. Do not infer a
reuse edge solely from matching a printed buffer/barrier name. Do not add a
full-operation completion edge when the instruction guarantees only reads.
The Program projection must preserve endpoint meaning and guarded iteration
distance; it is not an unconditional edge dump.

## 4. Slice A acceptance

New tests must cover:

1. One original copy referenced by multiple participant cells: one transaction
   and unchanged original work, not one payload per reference.
2. Two distinct copies with the same barrier slot: two transaction identities.
3. Implicit elected issuers versus explicit expect from one or many threads,
   including branch-restricted active domains and split-source election gaps.
4. Separate expect and arrival obligations for arrive-and-expect.
5. FP16/FP32 logical tiles, nonzero region offsets, allocation padding and
   unpacked FP4 ceil-byte conversion.
6. Context-dependent extents/operands, nonzero loop origins and independent
   same-name axes; no temporal-count multiplication or coordinate capture.
7. Unsupported payload/issuer/address forms remain records with local gaps.
   Missing implicit endpoints must not become a fabricated paired transaction.
8. Frozen GEMM: A and B each 16,384 bytes per issuer occurrence; GQA half-Q
   copies each 8,192 bytes and K/V each 16,384 bytes. These are individual
   payload checks, not yet a claim about generation totals.
9. GELU/Sum acquire no artificial TMA transactions. All four retain original
   owner/work inventories.
10. A billion-round symbolic case produces source-structure-sized output.

Run the prior 822 parser regressions plus the new tests in the pinned remote
environment, record elapsed time, and obtain independent code review before
commit. Local syntax checks do not replace the real TileLang regression.

The final milestone remains the four frozen examples through Program/analyze
and model/joint JSON, HTML, CSV and Perfetto, with reasonable latency,
workload, dependencies and attribution. Slice A alone does not meet that gate.

## 5. Slice A implementation record

`dependencies/transactions.py` consumes the original synchronization inventory
and operation owners. It does not visit statements or alter queue/barrier
progression. Central records are `TransactionAmount`, `CopyTransaction`,
`ExplicitTransactionExpectation` and `TransactionFacts`.

The implementation preserves both original implicit endpoints, uses the
existing issuer-count routine, validates original region arithmetic and checks
amount uniformity before multiplication. The uniformity check currently uses
the whole active thread box, a sufficient but potentially conservative
condition compared with only the elected issuer subset. A failed uniformity
interpretation retains the expression and unknown aggregate, not a guessed
sum. Explicit instruction amounts also retain the uint32 conversion boundary.

The recorded slot is an address fact, not an address/generation certificate.
Original slot evaluation and bounded slot interpretation remain the existing
`rank_sync_streams`/`slot_visits` responsibility when constructing the
generation relation in Slice B.

R1 (`/tmp/transactions-r1.RL3rli`) had 10 failures and 13 passes in 17.99 seconds:
the implementation used deferred Python equality where an explicit TIR EQ was
required, and the FP4 test used an unsupported type spelling. R2 corrected
equality and passed 24 tests in 12.68 seconds, with one remaining failure:
the installed TVM FFI does not construct the unpacked FP4 type present in the
inspected source. No environment upgrade or test skip was used to hide this.
The FP4 checks now exercise the isolated payload conversion with even/odd
element counts; they do not claim successful FP4 kernel capture.

R3 (`/tmp/transactions-r3.09gnx6`) passed the 29-test focused suite in
**14.30 seconds**. FP16/FP32 and the four frozen examples use real captured IR.
GEMM retains two 16,384-byte payloads; GQA retains two 8,192-byte half-Q
payloads and separate 16,384-byte K/V payloads. These are per-issuer source
occurrence values, not new workload or established barrier-generation totals.
Independent code review passed for Slice A. Its separate focused execution
passed **29 tests in 18.67 seconds**. Additional independent probes checked
12 coordinate pairs in nested loops with identically printed but distinct
axes, and six explicit expect values spanning zero through the uint32 and
int64 boundaries. The complete parser regression passed in the same frozen
R3 candidate: **851 passed, no skips, 313.80 seconds** (the previous 822 tests
plus 29 new tests). This checkpoint does not establish transaction-generation
closure, handoff, Program wiring or final numerical/report acceptance.
