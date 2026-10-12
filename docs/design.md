# Design

## Principles

1. **Model the compiled program.** The input is TileLang's module right after
   `PipelinePlanning`: tile operations are still whole operations, and the
   compiler has already chosen warp-specialized roles, pipeline stages, ring
   buffers and copy engines. Launch facts (threads, dynamic shared memory,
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
source (TMA, cp.async, WGMMA, MMA). TileLang 0.1.12 and 0.1.14 are supported;
other versions are refused. The compiler identity (version and a hash of the
installed sources and libraries) and the hash of the planned IR are recorded.

## Translation (`translate.py`)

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

## Residency and composition (`resources.py`, `backend.py`)

Resident CTAs per SM follow the CUDA occupancy rule: the minimum of the thread,
CTA, shared-memory and register limits. Shared memory is the device module's
dynamic size plus `ptxas` static size; registers come from `ptxas` (`nvcc
--resource-usage`, no GPU). TileSight is analyzed with one CTA per SM; with more
resident CTAs, the per-SM resource bound composes them (TileSight's
`resource_bound`) and `list_schedule` places the work units. The program-level
`equal_share` analysis is kept as an upper bound.

## Joint analysis (`joint.py`, `ncu.py`, `driver.py`)

An observation is adopted only if its symbol, grid, block, dynamic shared
memory and SM count equal the model's and, when the capture driver recorded
it, the compiled CUDA source hash matches. Adopted facts are applied one at a
time: SM clock (TileSight's `sm` clock override), L2/DRAM traffic (scaled per
access to the measured totals; not adopted when local-memory spills are
present), and NCU's resident-CTA limit when it differs. The measured time is
only compared. TileSight's `H200_SXM` defines no L2 or DRAM clock, so those
domains are not overridden.

## Diagnoses (`diagnose.py`)

Each diagnosis is computed from the analysis and states `detected`,
`not_detected`, `inconclusive` or `not_evaluated`, with its values and
assumptions; thresholds are in `POLICY`. `latency_exposure` is a screening rule
from compile facts (resident warps per SM), not a correction.
