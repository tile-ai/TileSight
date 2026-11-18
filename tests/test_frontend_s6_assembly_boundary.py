from tilesight_for_tilelang.frontend.dependency.assembly_boundary import close_async_boundaries
from tilesight_for_tilelang.frontend.dependency.contracts import DependencyPlan, Region, Constraint


def plan(link, same=False):
    p = DependencyPlan()
    p.regions = {r:Region(r, 'pipeline' if same else 'segment', r, 'test',
                        axis={'axis_id':'i'} if same else None) for r in ('a','b')}
    p.structure = dict(kind='serial_loop', axis={'axis_id':'k'}, items=[
        dict(kind='region', region_ref=r) for r in ('a','b')])
    p.async_protocol = dict(links=[link])
    return p


def link(a=0,b=0, source='a',target='b'):
    return dict(source=dict(region=source,event='x',iterations={'k':a}),
                target=dict(region=target,event='y',iterations={'k':b}),
                source_event='done',target_event='start')


def test_outer_round_dominates_lexical_order():
    for a,b,source,target,expected in ((1,0,'a','b','unresolved'),
            (0,1,'b','a','serial_iteration_completion'),
            (0,0,'a','b','sequential_region_completion')):
        p=plan(link(a,b,source,target));close_async_boundaries(p)
        assert p.async_protocol['assembly_coverage'][0]['disposition']==expected


def test_same_region_matching_phases_requires_matching_distance():
    row=link(source='a',target='a')
    row['source']['iterations']['i']=0;row['target']['iterations']['i']=1
    p=plan(row, same=True)
    p.regions['a'].constraints=(Constraint('x','done','y','start',0,()),)
    close_async_boundaries(p)
    assert p.async_protocol['assembly_coverage'][0]['disposition']=='unresolved'
    p.regions['a'].constraints=(Constraint('x','done','y','start',1,()),)
    close_async_boundaries(p)
    assert p.async_protocol['assembly_coverage'][0]['disposition']=='region_constraint'


def test_independent_overlapping_outer_ranges_are_not_equal_rounds():
    span=dict(start=0,stop=8,step=1)
    p=plan(link(span,span));close_async_boundaries(p)
    assert p.async_protocol['assembly_coverage'][0]['disposition']=='unresolved'
    p=plan(link(dict(parameter='k',offset=-1),dict(parameter='k',offset=0)))
    close_async_boundaries(p)
    assert p.async_protocol['assembly_coverage'][0]['disposition']=='serial_iteration_completion'
