"""Exact election cardinality without inventing the elected lane identity."""
from itertools import product
from .contracts import Fact
from .semantics import describe


def bind_count(builder, ctx, axes, domain):
    unknown = domain['unresolved_guards']
    if len(unknown) != 1 or domain['joint_guards']:
        return
    x_axes = [i for i, axis in enumerate(axes) if axis.get('tag') == 'threadIdx.x']
    if len(x_axes) != 1:
        return
    x_index = x_axes[0]
    # Lowering commonly keeps unit y/z launch dimensions. They do not change
    # the x-lane warp layout; nontrivial multidimensional launches need their
    # own helper/layout proof rather than silently using x as a linear ID.
    for i, axis in enumerate(axes):
        if i == x_index:
            continue
        if (axis.get('tag') not in ('threadIdx.y', 'threadIdx.z') or
                any(f.state != 'known' or type(f.value).__name__ not in ('IntImm', 'int')
                    for f in (axis['lower'], axis['extent'])) or
                int(axis['lower'].value) != 0 or int(axis['extent'].value) != 1):
            return
    ref, polarity = unknown[0]
    expression = builder.m.expressions[ref]
    if expression.opcode != 'Call':
        return
    rule = describe(expression.raw)[0].get('thread_election')
    if not rule:
        return
    origin = builder.m.contexts[builder.expression_contexts.get(ref, ctx.context_id)]
    if origin.context_id == ctx.context_id:
        return
    incoming = builder.participants(origin).value
    candidate = domain['candidate_domain']
    residual = set(candidate['residual_guard_refs']) - set(domain['activation_guards'])
    if (residual != {(ref, polarity)} or incoming.get('selection') or
            not incoming['exact_membership_when_active'] or incoming['joint_guards'] or
            incoming['frame'] != domain['frame'] or candidate['exact_points'] is None):
        return
    source = incoming['exact_points']
    if source is None:
        if not incoming['full_cta_when_active']:
            return
        if any(f.state != 'known' or type(f.value).__name__ not in ('IntImm', 'int')
               for axis in axes for f in (axis['lower'], axis['extent'])):
            return
        source = tuple(product(*(range(int(a['lower'].value), int(a['lower'].value)+int(a['extent'].value)) for a in axes)))
    source = set(source)
    target = set(candidate['exact_points'])
    if not target <= source:
        return
    warps = {}
    for point in source:
        warps.setdefault(point[x_index] // 32, set()).add(point)
    # The pinned helper passes 0xffffffff to elect.sync. All lanes named by
    # that mask must reach the instruction; a partial incoming warp does not
    # prove either its selected count or its deterministic leader identity.
    if any({p[x_index] % 32 for p in active} != set(range(32)) for active in warps.values()):
        return
    cohorts, count = [], 0
    for warp, active in sorted(warps.items()):
        kept = active & target
        if not kept:
            continue
        eligible = warp == 0 if rule['first_cta_warp_only'] else warp % rule['eligible_warp_stride'] == 0
        # A lane filter AFTER election can discard the unspecified winner.
        # Only a whole source cohort may retain an exact selected count.
        if eligible and kept != active:
            return
        elected = 1 if eligible else 0
        selected = elected if polarity else len(kept) - elected
        count += selected
        cohorts.append(dict(warp=warp, candidate_points=tuple(sorted(kept)), selected_count=selected))
    domain['count'] = Fact.known(count, ctx.context_id, (ref,))
    domain['selection'] = dict(kind='warp_election', condition_ref=ref, polarity=polarity,
        invocation_context_ref=origin.context_id, cohorts=tuple(cohorts),
        lane_identity='unspecified_active_lane', count_when_active=count,
        membermask=0xffffffff, identity_rule='deterministic_membermask')
    # exact_points and exact_membership_when_active intentionally stay unknown.


def identity(domain):
    """Stable symbolic thread set; does not assign a concrete lane number.

    PTX elect.sync chooses the same leader for the same membermask. Separate
    source calls therefore share this identity when their proved cohorts do.
    """
    selection = domain.get('selection') or {}
    if selection.get('identity_rule') != 'deterministic_membermask':
        return None
    if any(c['selected_count'] and (len(c['candidate_points']) != 32 or c['selected_count'] not in (1, 31, 32))
           for c in selection['cohorts']):
        return None
    return (tuple(domain['frame']), 'warp_election', selection['membermask'],
            tuple((c['warp'], c['selected_count']) for c in selection['cohorts'] if c['selected_count']))
