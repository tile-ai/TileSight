"""Scheduling endpoint projection; never produces memory-publication evidence.

Semantic completion proofs remain owned by their protocol solver. A backend
with whole-operation start/done endpoints may conservatively delay source-buffer
reuse until a transfer is entirely done, without inventing a second operation
or a second workload.
"""


def source_endpoint(phase):
    if phase == 'source_read_done':
        return 'done', ('source_read_uses_whole_transfer_done',)
    return phase, ()
