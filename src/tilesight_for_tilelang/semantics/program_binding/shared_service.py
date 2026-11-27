"""Map frozen bank demand to the public priced-traffic contract.

Load.bytes and register/payload traffic remain semantic bytes. SMEM traffic is
explicitly labelled service-equivalent bank bytes. GenericOracle then binds
service with the current clock, utilization and residency in both backends.
"""
from dataclasses import replace

POLICY = 'shared_scalar_read_32bank_service/v1'


def context_with_shared_service(program, context=None):
    from tilesight.modeling.program.options import Context, TrafficAssumption
    from tilesight.modeling.program.contract import walk_ops
    from tilesight.modeling.program.cache_binding import access_id_for
    from tilesight.modeling.program.traffic import Traffic
    context = context or Context()
    assumptions = dict(context.traffic_assumptions)
    sites = tuple(site for launch in program.launches
                  for site in walk_ops(launch.body, launch.name))
    # TileSight resolves access-ID assumptions before path assumptions. Expand
    # an affected inherited ID to its individual sites before changing just one
    # read's service demand; an alias must not change another read's traffic.
    affected_ids = {access_id_for(site) for site in sites
                   if dict(site.op.metadata).get('shared_read_service_bytes') is not None}
    for identity in affected_ids:
        inherited = assumptions.pop(identity, None)
        if inherited is not None:
            for site in sites:
                if access_id_for(site) == identity:
                    assumptions[site.path] = inherited
    changed = False
    for site in sites:
        demand = dict(site.op.metadata).get('shared_read_service_bytes')
        if demand is None:
            continue
        op = site.op
        if op.source != 'smem' or op.destination != 'register' or op.engine != 'ldst' or op.bytes is None:
            raise ValueError('shared service requires a scalar on-chip read')
        # Preserve any existing context's other traffic fields. The layout
        # fact owns this one service-demand field, never NCU global traffic.
        previous = assumptions.get(site.path)
        traffic = (previous.traffic if previous else
                   Traffic.on_chip_move(op.source, op.destination, op.bytes))
        assumptions[site.path] = replace(previous or TrafficAssumption(traffic, POLICY),
            traffic=replace(traffic, smem_read_bytes=demand),
            source=POLICY + ':smem_service_equivalent_bytes;payload_and_register_bytes_unchanged')
        changed = True
    return replace(context, traffic_assumptions=tuple(assumptions.items())) if changed else context
