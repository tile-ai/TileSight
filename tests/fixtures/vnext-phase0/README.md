# Semantic bundle codec fixtures

The maintained `generated/vnext-*.json` files exercise the current bundle
codec: one valid bundle and independent invalid purity, topology, layer
separation, action coverage, identity, lane, loop context, grouping and schema
cases. Tests assert the actual diagnostic and reject changes to facts_digest.

Versions sharing the same rejection rule are tested by parameter mutation of
the valid payload, not by retaining a full copy for each historical version.
The 1.22 fixture additionally checks the semantic-schema diagnostic and remains.

`generate_vnext_phase0_serialized_fixtures.py` regenerates these intentional
examples after a reviewed schema change. It is not run to repair expectations
automatically. JSON formatting and file line endings are not semantic truth.

The former manifest mixed raw hashes from Windows and Linux and referenced
four untracked historical artifacts. That historical-file existence test is
retired; current codec/diagnostic and digest-tampering checks are retained.
Other GEMM/TIR files in this directory are not deleted by this cleanup.

The historical exit list is recoverable with
`git show 6fdee71439a478b4f08eaa4ec2d968197da73ddb:docs/plans/contracts-cleanup-batch1-20260920-cn.md`.
It is not a current implementation plan.
