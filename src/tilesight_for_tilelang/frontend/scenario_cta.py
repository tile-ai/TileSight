"""S4's fixed representative CTA; launch facts only, no path queries."""


POLICY = 'representative_cta_zero'
ASSUMPTIONS = (POLICY, 'cta_work_variation_not_covered')


def bind_cta_zero(module):
    """Use one coordinate for the whole scenario, including empty branches.

    A CTA is also needed by address/work consumers without CTA predicates.
    Bind it once from the existing launch facts rather than discovering a
    predicate through a second query walk. Branch truth remains S4's ordinary
    selection responsibility; WS temporal guards retain their own policy.
    """
    axes = {a['axis_id']: a for ctx in module.contexts.values()
            for a in ctx.axes if a['kind'] == 'CTA'}
    binding = {}
    for sid, axis in axes.items():
        lo, extent = axis['lower'], axis['extent']
        if any(f.state != 'known' or type(f.value).__name__ not in ('IntImm', 'int')
               for f in (lo, extent)):
            return {}, 'unresolved', 'cta_launch_domain_unresolved', axes
        lower, count = int(lo.value), int(extent.value)
        if count < 0:
            return {}, 'unresolved', 'cta_launch_domain_invalid', axes
        if count == 0:
            return {}, 'inactive', 'empty_cta_launch_domain', axes
        if not lower <= 0 < lower + count:
            return {}, 'unresolved', 'representative_cta_zero_outside_launch', axes
        binding[sid] = 0
    return binding, 'selected', None, axes
