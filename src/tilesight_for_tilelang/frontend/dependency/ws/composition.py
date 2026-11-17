"""Connect ordinary TMA obligations to proved external WS completions.

No protocol is solved here. Exact source identity, single-invocation placement,
channel closure and a done-to-release proof are required for discharge. The
proof is referenced rather than cloned into an ordinary-region dependency.
"""


def compose_external_completions(plan):
    proofs = {}
    for scope, prepared in plan.preparations.items():
        analysis = prepared.protocol_analysis
        closed = {(c['storage_ref'], c['slot']) for c in analysis.get('channels', ())
                  if c['status'] == 'closed'}
        for stream in analysis.get('streams', ()):
            if not stream.get('external') or stream['action'] != 'submit' or stream['loop_ref'] is not None or stream['count'] != 1:
                continue
            key = (stream['storage_ref'], stream['slot'])
            if key not in closed:
                continue
            for i, relation in enumerate(analysis.get('relations', ())):
                coordinates = relation['source_coordinates']
                if (relation['source'] == stream['event_ref'] and
                    relation['reason'] == 'tma_transaction_complete' and
                    relation['source_location'] == 'external' and
                    relation['source_event'] == 'done' and
                    (relation['storage_ref'], relation['slot']) == key and
                    coordinates['kind'] == 'once' and coordinates['count'] == 1 and
                    coordinates['first'] == stream['first']):
                    proofs.setdefault(stream['event_ref'], []).append(dict(
                        preparation_ref=scope, relation_index=i, storage_ref=key[0], slot=key[1]))
    for region in plan.regions.values():
        if region.kind != 'segment':
            continue
        resolutions = []
        for row in list(region.requirements):
            evidence = proofs.get(row['owner'])
            if row['code'] != 'tma_completion_generation_unresolved' or not evidence:
                continue
            region.requirements.remove(row)
            resolutions.append(dict(obligation=row, proofs=tuple(evidence),
                                    resolution='external_ws_transaction_completion'))
        if resolutions:
            region.boundary['tma_completion_resolutions'] = tuple(resolutions)
