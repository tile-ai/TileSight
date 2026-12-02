# Compiler cost inference

The S1–S7 frontend enables NVCC cost inference by default:

```python
profile_frontend_request(request, infer_nvcc=True)
profile_frontend_request(request, infer_nvcc=False)  # original IR cost accounting
```

The CLI accepts `--infer-nvcc` and `--no-infer-nvcc` on the frontend route.
The runtime and S1–S7 scan runners expose the same options. These are model
options; they do not change CUDA source, NVCC options, or NCU collection.

## Boundary

S5 records source work. S6 creates the authoritative execution model and closes
instance quantities. While sealing that model, it also detaches typed expression
fingerprints and statement-local consumer evidence. The optional `NVCC-infer`
step consumes only the sealed S6 model and final events. S7 consumes its cost
plan mechanically. Neither backend performs compiler-semantic inference.

The inference step does not call Query, reselect branches, evaluate loops, or
dereference S3/S4/S5 objects. It preserves S6's regions, actors, iterations,
dependencies, operation identities and non-scalar costs. It does not estimate
compiler register allocation or change residency.

The initial rules are compiler-choice approximations supported by the CUDA
12.9 / `sm_90a` compilation audit, rather than guarantees about every NVCC
release. The report explicitly says that the compiler version is not verified
by a model-only request. Other targets retain the original cost. Debug and
explicitly disabled optimization configurations bypass the rules; explicit
`--fmad=false` disables contraction.

## Initial rules

| Rule | Required evidence | Cost effect |
| --- | --- | --- |
| Pure common subexpression | Identical typed trees, constants and storage/symbol identities; same statement, S6 region, participants, guards, bindings, iteration and allocation; equal quantities | Divide one issue budget among equivalent occurrences |
| FP32 multiply/add contraction | A direct float32 multiply/add pattern; one eligible producer and one consumer; matching execution/quantity domain; contraction enabled | Retain one consumer issue and zero the producer issue cost |
| 32-bit AND/XOR composition | Matching int32/uint32 types; direct AND/XOR pattern; a single consumer and matching execution/quantity domain | Retain the XOR issue and zero the AND issue cost |

Opaque side effects, collectives, volatile scopes and unsupported expression
forms prevent admission. Memory reads may identify inputs within an admitted
statement, but no read/write operation or memory quantity is removed. Statements
on opposite sides of a store cannot share an inferred cost. The initial version
does not infer cross-statement, cross-loop or cross-thread reuse, packed-lane
coalescing, arbitrary floating-point reassociation, or whole-function libdevice
simplification. Missing evidence leaves the existing model in place.

The graph remains a source-model graph: distributing a shared issue budget does
not reconstruct the actual compiler's producer placement or instruction
schedule. This is an explicit cost approximation.

## Products and repeated analysis

`CompilerCostPlan` records the enabled state, rule version, assumed compiler
profile, target, flags, affected S6 event IDs, cost scales and rule/group IDs.
The report exposes it as `compiler_inference`. The detached table ledger stores
the plan and the original quantities of changed operations under
`nvcc_semantic_work`; S6 quantities remain unchanged.

S7 changes only the scalar `operation_count` used for pricing. Source quantities
remain available for audit; the backend's totals must not be mistaken for a
measurement of dynamic SASS instructions. The resulting detached table digest
includes inference policy and changes. Model and joint analysis reuse that same
table, so occupancy/clock/traffic rebinding cannot apply inference twice.

Disabling inference preserves original operation costs. It still records the
disabled policy in the table ledger, so its digest need not equal a pre-feature
table digest. NCU identity association is unchanged.
