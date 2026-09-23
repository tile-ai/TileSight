# Retained regression inputs

These JSON files were moved without reserialization from `docs/manifests/` at
frozen commit `6fdee71439a478b4f08eaa4ec2d968197da73ddb`. They are consumed by
existing tests and anchor tools, not current support declarations. Their
historical versions, digests, and expected values are unchanged.

Embedded old result paths are provenance, not additional implicit loader
inputs. In particular, the wave-boundary fixture's `result_indexes` and
`split_manifest` refer to its original experiment context. Resolve such a
historical path with `git show 6fdee71439a478b4f08eaa4ec2d968197da73ddb:<path>`;
do not rewrite old digests or claim those experiments were rerun.

`.gitattributes` preserves the exact raw bytes on all platforms. Changes to a
fixture require independent justification rather than automatic regeneration
to accommodate an unexplained regression.
