# Event timeline integration

The original backend remains the default at `75428c41b7a1127497151a3db4316a1223d342cf`.
Event scheduling uses a separate clean checkout at
`cbb91d471e83af70fdf7509aed4638a4c2196c8f`. The patch adds an optional
post-cost region provider, consumption of its actual
completion trace, and launch-local traffic denominator caching for that route.
It does not change the cost oracle, cache model, spatial model, or default search.

Prepare the integration without editing the original checkout:

```sh
python tools/prepare_timeline_backend.py --base /path/to/tilesight --output /path/to/tilesight-event
export TILESIGHT_SOURCE_ROOT=/path/to/tilesight
export TILESIGHT_EVENT_SOURCE_ROOT=/path/to/tilesight-event
```

The installer makes a detached worktree with a reproducible integration commit.
Do not import the two checkouts in one Python process.

For the S1–S7 frontend, use the existing scan entry:

```sh
python tools/frontend_s3_scan.py --suites examples --stop-after S7 \
  --schedule-backend event_timeline --output /tmp/examples-event
```

For a saved closed table (no compiler or frontend needed):

```sh
python tools/analyze_program_table.py program-table.json \
  --schedule-backend event_timeline --output /tmp/replay-event
```

`frontend.assembly.analyze` and `semantics.program_binding.analyze_table` accept
`schedule_backend` and `timeline_options={"timeout_s": 120}`. The older staged
closed-table route also exposes the option through the CLI and examples runner;
the legacy automatic-buffer frontend does not. Selecting that unsupported
combination produces an explicit error, not a silent change of model route.
Joint analysis retains the selected backend and reruns it with updated costs.

The event model uses zero-duration logical launch, resource-gated execution and
actual completion events. Queues are unbounded. Explicit dependency edges carry
actor issue order; the list of operations does not imply an order. Resources
are shared across actors. Ties are deterministic FIFO with operation IDs as a
stable seed. This is a finite execution model, not an optimal periodic schedule
or a claim about the exact arbitration policy of a GPU.

`event-timelines.json` records launch, execute, done, resource reservations and
input digests. Native completion traces include queue wait, while service traces
contain only actual resource occupancy. Finite-domain cuts are reported; S7's
serial entry and exit regions remain authoritative. No new dependency is inferred.

This first implementation does not compress repeated simulator states. Very
large finite timelines can still exhaust the time or memory budget. Such runs
must remain timeouts rather than being counted as supported latency results.

Traffic denominators are cached by `(loop_id, work_group_id)` only when the
explicit scheduling provider is selected. Each launch and analysis scenario owns
a fresh cache, created after traffic facts have been bound. The original summation
order, unknown traffic propagation, operation shares, and scheduling are unchanged.
The default TileSight search route does not enable this cache.
