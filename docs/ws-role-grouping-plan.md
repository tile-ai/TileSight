# WS role grouping and synchronization inventory

## Scope and ownership

Replace pairwise lowest-common-ancestor scope creation with role-component
grouping. This change addresses false nested WS scopes in the frozen 273-case
P1 scan at `d557152`; it does not implement P2 protocol solving or unrelated
participant/value-binding repairs.

Structure identifies thread roles and their synchronization associations. It
retains role-local ordered tree references, loop headers, conditions, operation
identities and synchronization operands. P1 specializes actual context bindings
while preserving primary symbolic coordinates. P2 alone solves arrival counts,
barrier generations, launch/completion edges and iteration distances. Structural
associations are not dependency edges and do not claim that two role ordinals
denote the same generation.

## Recognition

1. Collect recurrent role fragments under the same enclosing temporal epoch,
   physical thread frame and explicit compiler boundary. A role's startup,
   loops and drain remain ordered references to the owning structure tree.
2. Inventory addressed synchronization calls: storage identity, element-index
   expressions, call kind, wait/contribution/transaction-expectation action,
   original arguments, enclosing loops and operation identity. An expectation
   declaration alone is not an arrival contribution. Ordinary CTA synchronization
   and two waits alone do not establish a producer/consumer association.
3. Associate disjoint role domains using complementary contribution/wait calls
   on the same storage with potentially overlapping element domains. Provably
   disjoint elements do not connect. Unresolved symbolic overlap is explicitly
   recorded as a candidate association, not exact element/generation matching.
   Compute each endpoint's slot range independently over its own loop coordinates;
   `bar[k]` and `bar[k+1]` are not disjoint merely because same-round indices differ.
   Include `tl.mbarrier_arrive` and `tirx.ptx_arrive_barrier` arrival spellings;
   `arrive_expect_tx` contributes an arrival, whereas `mbarrier_expect_tx` alone
   does not. Implicit TMA completion/emit-arrive inference is outside this patch;
   keep its original operation, operands and annotations for the later solver.
4. Compute connected role components before choosing their common ancestor.
   Connected A/B/C roles create one scope, even when `else: if` places B/C under
   a deeper syntactic ancestor. Keep compiler-marked boundaries authoritative;
   do not merge separate enclosing epochs or explicit compiler scopes.
5. Preserve separate association components in the report if they share a
   structural anchor. Do not infer cross-component ordering. Nested independent
   boundaries remain distinct; source ownership remains unique.

## Products and transport

Extend the existing WS contract additively with synchronization action/operands,
symbolic loop context, role-association records and connected components. Keep
the ordered tree as the authority for launch order; an expression operation
inventory is not an unconditional issue-order list. Export the same inventory
from structure, branch selection and P1. Rebinding must refresh identities and
associations for the selected tree without rediscovering or splitting boundaries.
Transport declared role membership by source, physical domain and enclosing epoch;
never infer membership again from all recurrent descendants under the anchor.
Independent components sharing an anchor remain separate component records.

## Validation and review

Independent plan review precedes implementation. Native tests cover nested
three-role thread syntax, connected versus disjoint barrier elements, waits-only,
independent allocations, sequential explicit scopes and separate temporal epochs.
Check unique source ownership, role-local tree order, symbolic parity/slot and
loop headers through selection/P1; test separate components at one anchor.
Include shifted iteration coordinates and an unrelated recurrent role inside the
same structural anchor to test conservative slot association and closed membership.
Run the four example comparison against the completed prior milestone, then the
six false-nesting cases and a frozen full P1 scan. Report remaining diagnostics
by owning pass; do not hotfix unrelated failures. Independent code review follows
implementation before this stage is declared complete. GEMM/GQA final latency
remains pending the P2 WS solver.

## Completed validation (2026-10-29)

Independent plan and code review passed. Marker boundaries preserve established
fine-grained roles even when an enclosing thread arm also contains unassociated
work. The latter retains its participants as common scoped work.

Native regression: 110 tests passed in 4.18 seconds. Four-example comparison
preserved source workload and status; GELU remains 126.7032036458077 us and Sum
43.63539435386268 us at residency 1. GEMM/GQA P1 is complete; final WS modeling
remains pending P2. The final frozen P1 scan completed 273 cases in 807.13 seconds:
215 complete, 37 with local diagnostics, 21 entry/capture failures, zero report
generation failures. All six false-nesting diagnostics disappeared. Among 36 WS
cases, 24 have no local WS diagnostics and 12 retain concrete gaps. MLA became
complete. Shared Expert now exposes consumer-subdomain issues previously hidden
behind the nested boundary; unresolved loop bounds remain.

Evidence: `/data/home/ang.gao/development/ws-grouping-20261029-r1/accepted-scan/`
and `accepted-examples/`. The 243-file source/catalog digest is
`f547d2f120bef5a5b3dadd8c80174b2a1182f6eda7b710a3cd3f5e9e8495d368`.
The earlier `full-scan/` attempt was stopped and superseded following review;
it is not acceptance evidence.
