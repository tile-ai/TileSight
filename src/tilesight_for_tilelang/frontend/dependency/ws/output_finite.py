"""Keep finite occurrence identity at the common Region export boundary.

Only already selected finite prefixes/suffixes are materialized. The recurring
core and opaque independent loop sections retain their compact representation.
"""


def occurrences(selected):
    for ref, part in selected:
        span = part['coordinates']
        for i in range(span['count']):
            yield ref, dict(part, coordinates=dict(span,
                first=span['first'] + i * span['step'], count=1))


def relation_pieces(rows, finite_refs):
    for row in rows:
        split = any((row[side+'_domain_ref'], row[side+'_partition']) in finite_refs
                    and row[side+'_coordinates']['step'] > 0
                    and row[side+'_coordinates']['count'] > 1 for side in ('source','target'))
        if not split:
            yield row
            continue
        # Paired ranks, never the Cartesian product of endpoint coordinates.
        for i in range(row['source_coordinates']['count']):
            endpoints = {side+'_coordinates': dict(row[side+'_coordinates'],
                first=row[side+'_coordinates']['first']+i*row[side+'_coordinates']['step'],
                count=1) for side in ('source','target')}
            if 'pair_ranks' in row:
                start=row['pair_ranks'][0]+i
                endpoints['pair_ranks']=(start,start+1)
            yield dict(row, **endpoints)


def alias(aliases, row, side):
    ref, part = row[side+'_domain_ref'], row[side+'_partition']
    return aliases.get((ref,part,row[side+'_coordinates']['first']), aliases.get((ref,part)))
