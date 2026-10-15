# Design

## Principles

1. **Model the compiled program.** The input is TileLang's module right after
   `PipelinePlanning`: tile operations are still whole operations, and the
   compiler has recorded roles, pipeline stages, ring buffers and copy intent.
   Some software-pipeline issue order is still a plan at this point, before
   `InjectSoftwarePipeline`. Launch facts (threads, dynamic shared memory,
   instruction families) come from the device module of the same lowering.
2. **One lowering, public interfaces.** `tilelang.lower(..., enable_device_compile=False)`
   with a TVM pass instrument; no private TileLang functions. A lowering that
   raises is a refusal (`LOWERING_FAILED`).
3. **TileSight prices everything.** The adapter emits a TileSight program and
   never adds a cost of its own. Throughput, cache behavior, pipelining and the
   placement of CTAs on SMs are TileSight's.
4. **Refuse rather than default.** A missing fact or an unsupported construct
   produces a refusal code and message. Approximations that remain are written
   into the report notes.

## Capture (`capture.py`)

A pass instrument keeps the module after `PipelinePlanning`; exactly one such
snapshot and exactly one device kernel are required. The device module gives
threads, dynamic shared memory and the instruction families in the generated
source (TMA, cp.async, WGMMA, MMA). Capture accepts TileLang 0.1.12 and 0.1.14;
other versions are refused. The finite protocol proofs below are validated
and admitted only for 0.1.12, independently of capture compatibility.
The compiler identity (version and a hash of the
installed sources and libraries) and the hash of the planned IR are recorded.

## Translation (`translate.py`)

Translation uses one semantic interpretation, not competing old and new parsers:

`translate.py` is the public orchestrator. `semantics/analyze.py` interprets
the tree and `semantics/program.py` normalizes its result. Shared data contracts,
including protocol results, live in `semantics/contracts.py`. Compatibility
aliases in the old module refer to these definitions, not a second parser.

1. Extract a statement tree from the planned IR objects. Stable occurrence
   references identify statements within that snapshot; printed TIR is a
   diagnostic representation, not the parsing input.
2. Interpret the tree with scoped expression, branch, loop and thread-domain
   contexts. Deferred element operations retain their definition-time context.
   An unresolved control value cannot silently inherit a later assignment.
3. Attach operation-local access and work facts. Physical storage identity is
   distinct from a logical value version. Accesses retain indices, predicates,
   participation domains and unique footprints separately from executed work.
4. Normalize roles, iteration windows and supported value versions. The target
   projection must preserve those facts; it cannot reinterpret an unsupported
   partial read as a whole-buffer operand.
5. Emit one official Program and its source map. Model analysis, joint analysis
   and reports reuse that representation. The adapter does not assemble a
   separate timing model or scheduler.

**State boundaries.** A preceding write satisfies a read only when its storage,
coverage and participating execution domain match. Register recurrence, ring
reuse and cross-role or nested state are different contracts. Unsupported
cross-scope value transfers and implicit accumulations that require different
input/output versions are refused. This is an adapter representation boundary,
not evidence that the source kernel is invalid.

**Tensors and tiles.** A copy between a global tensor and an on-chip buffer
becomes a tile load or store. Per dimension the region is a tile walked by one
axis (a grid axis, a loop, or part of a grid axis split by `//` or `%`), a pick
(one index per CTA), or the whole dimension. A region that covers part of a
dimension (a fixed range, block `h` of every `m` blocks, the tiles of an
axis that does not span the dimension, or a pick over fewer indices than the
dimension has) reads its own declaration of that part: the same bytes,
re-indexed. Overlapping declarations of one tensor are allowed with a note,
because the cache model sees them as separate tensors.

**Roles and pipelines.** Branches on contiguous thread ranges around tile
operations are warp-specialized roles; a branch with only loads is a producer.
A shared buffer indexed by `(k + c) % S` in the loop is an `S`-slot ring; read
and write slot offsets and dataflow between operations give each operation's
iteration window. Hand-peeled first and drained last iterations are re-rolled.
Named barriers between roles become schedule constraints with the iteration
distance their generations imply.

**Element statements.** A store `t[idx] = f(...)` runs once per point of its
lane space: the enclosing `T.Parallel` loops, element loops written per thread
(vectorized, unrolled, or serial loops of stores with independent iterations),
and, for code outside `T.Parallel` that indexes by `threadIdx.x` or writes
thread-private storage, the threads themselves. A thread predicate such as
`tx % 32 == 31` selects an evenly spaced set of threads. Thread-private `local`
arrays are per-thread arrays; a `local.var` that holds data is one value per
lane or per thread; a `local.var` that holds an index is substituted.
`f`'s work is counted per element after common sub-expressions are merged and
multiply-adds fused. Reads and writes of global memory inside element statements
become loads and stores of the tile the lanes cover; several lanes in one
dimension must form one contiguous range, and an index that is affine only as a
flat offset reads the tensor as one dimension.

An accumulation `t = t + f`, `max`, `min`, or a select that keeps an extremum,
over lanes that do not index `t` becomes element work followed by a reduce. A
serial loop whose iterations depend on each other in any other way (a scan, a
recurrence) stays a loop, so TileSight sees its iterations in order.

**Trip counts and inputs.** Trip counts that depend on the CTA index are
evaluated per CTA and become TileSight work groups. `bindings` give shape
symbols, integer scalar parameters and the contents of small inputs that steer
control flow (sequence offsets, block tables); a read of declared contents is a
constant, or an affine expression when the contents are affine along the index.

## Residency and composition (`residency.py`, `backend.py`)

Model profiling runs TileLang lowering but no device compiler or register
allocator. Residency therefore comes from TileSight's own storage
accounting: the largest number of CTAs per SM, at most the architecture's
`max_blocks_per_sm`, for which both of TileSight's checks pass. The program
layer holds the declared shared and tensor memory of one work unit
(`Launch.storage_bytes`) against the capacity divided by the residency, the
same comparison `analyze` makes and repeats with `capacity_policy="error"`;
TileSight's liveness analysis of each work group also holds register fragments
against `register_capacity_per_sm`. The payload names what bounds the residency
and the storage per CTA that TileSight counted.

TileSight does not count registers the compiler allocates beyond the declared
buffers, register buffers outside a pipeline (its liveness analysis covers
pipelines; the report lists them), or the per-SM thread limit, so the residency
can exceed what the hardware allows; the joint analysis then adopts NCU's.

TileSight is analyzed with one CTA per SM; with more resident CTAs, the per-SM
resource bound composes them (TileSight's `resource_bound`) and `list_schedule`
places the work units. A launch with fewer CTAs than one wave holds is spread
over the SMs first, as TileSight's native executor does: `min(residency,
ceil(active CTAs / active SMs))` CTAs share an SM. The program-level
`equal_share` analysis is kept as an upper bound.

## Joint analysis (`joint.py`, `ncu.py`, `driver.py`)

An observation is adopted only if its symbol, grid, block, dynamic shared memory
and SM count equal the model's and, when the capture driver recorded it, the
compiled CUDA source hash matches. Adopted facts are applied one at a time: SM
clock (TileSight's `sm` clock override), L2/DRAM traffic (scaled per access to
the measured totals; not adopted when local-memory spills are present), and
NCU's resident-CTA limit when it differs and fits TileSight's declared storage.
The measured time is only compared. TileSight's `H200_SXM` defines no L2 or DRAM
clock, so those domains are not overridden.

The emitted Program is shared with model analysis. Residency changes replace
the public launch condition without rebuilding or reinterpreting the source.
Tests compare this replacement with constructing the same Program at each
residency. Synthetic observations are used only for interface tests; they are
not measured performance evidence, and version-mismatched historical
observations retain the normal identity checks.

## Program emission and report attribution

Each Builder return value is recorded by its actual operation ID and launch.
Representation conversions are emitted explicitly so that both the transfer
and conversion have a source. Builder-derived buffer releases are attributed
to the corresponding lifetime and readers, not presented as extra source
barrier calls. This attribution is fixed before adapter dependencies are added.

Additional relations carry event endpoints, structural scope, iteration
distance and their proof rule. They use the official immutable dependency
contract. An actor's issue sequence does not imply completion order; a release
at one reader's completion is not interchangeable with a derived multi-reader
Sync. A recorded source effect alone does not prove its timing constraint has
been represented.

Mapped input descriptors preserve proved indices and producer-to-value
projections; element counts alone are not address maps. TileSight records the
descriptor, while the adapter remains responsible for establishing that its
restricted projection is supported. Kernel-wide copy-family evidence remains
an explicitly labeled assumption where individual attribution is unavailable.

The same source map appears in JSON, operation CSV rows and HTML. Perfetto
annotations resolve actual analysis intervals by operation identity; they do
not infer origins from name suffixes or change timestamps and tracks. Source
identifiers refer to planned-IR statements, not final machine instructions.

## Finite protocol and compiler-plan proofs (`semantics/protocols.py`)

Source events retain occurrence identity, definition-time thread participation,
actual operation products and immutable pre-normalization boundary snapshots.
An effect is classified as official inference, an explicit relation, a verified
absorbed transformation, outside the timing model, or unsupported. Recording a
call does not by itself prove that its ordering has been preserved.

The supported contracts check ready/free barrier generations against the actual
ring slots, complete warpgroup participation, pending asynchronous groups and
wait frontiers. They emit necessary completion/issue relations through official
Program dependencies. They do not introduce synchronization costs or implement
a separate scheduling algorithm. Unsupported combinations remain refusals.

Compiler-plan evidence binds actual loop children to stage, order and asynchronous
producer annotations from the same traversal. The finite supported class has
copies at stage zero and synchronous GEMMs at one common maximum stage. Physical
epochs are mapped to logical iteration distances before adding completion edges;
a source-order distance-one edge is not assumed. Other stage arrangements are
refused. This is not a reconstruction of every instruction issue time.

Peeled and drained boundary normalization retains the original snapshots and
checks operation, access, issue and state relations. Its reported template-cost
approximation is not a claim of literal first/last-iteration timing or tensor
numerical equivalence. Compiler-plan witnesses and these limitations are exported
with the model results. Register-budget declarations are not measurements of
final register allocation.

## Diagnoses (`diagnose.py`)

Each diagnosis is computed from the analysis and states `detected`,
`not_detected`, `inconclusive` or `not_evaluated`, with its values and
assumptions; thresholds are in `POLICY`. `latency_exposure` is a screening rule
on the resident warps per SM, not a correction.
