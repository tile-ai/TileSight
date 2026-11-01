from tilesight_for_tilelang.semantics.scheduling_plan.ws_dependency.series import Series, equal_values, select


def test_large_domains_are_joined_without_unrolling():
    a, b = Series(0, 3, 10**12), Series(2, 5, 10**12)
    i, j = equal_values(a,b)
    x,y = select(a,i),select(b,j)
    assert x == y and x.first == 12 and x.step == 15
    assert x.last <= min(a.last,b.last)


def test_incompatible_residues_and_empty_domains():
    assert equal_values(Series(0,2,10),Series(1,2,10)) is None
    assert equal_values(Series(0,1,0),Series(0,1,1)) is None


def test_finite_startup_join_preserves_original_coordinate():
    i,j = equal_values(Series(0,1,1),Series(0,2,32))
    assert select(Series(0,1,1),i).count == 1
    assert select(Series(1,2,32),j).first == 1


def test_series_join_matches_small_enumerated_oracle():
    for first in range(-1,4):
        for step in range(1,5):
            a,b=Series(first,step,7),Series(2,3,5)
            expected=sorted(set(range(a.first,a.last+1,a.step)) & set(range(b.first,b.last+1,b.step)))
            joined=equal_values(a,b)
            actual=[] if joined is None else list(range(select(a,joined[0]).first,select(a,joined[0]).last+1,select(a,joined[0]).step))
            assert actual==expected


def test_nearest_finite_sources_and_successors_against_exhaustive_oracle():
    from tilesight_for_tilelang.semantics.scheduling_plan.ws_dependency.series import predecessors,successors
    for a0 in range(-2,4):
        for b0 in range(-2,4):
            for astep in range(1,5):
                for bstep in range(1,5):
                    a,b=Series(a0,astep,5),Series(b0,bstep,7)
                    av=[a.first+a.step*i for i in range(a.count)]
                    bv=[b.first+b.step*i for i in range(b.count)]
                    def expand(pairs):
                        return sorted((av[x.first+x.step*i],bv[y.first+y.step*i])
                                      for x,y in pairs for i in range(x.count))
                    for lo,hi in [(1,20),(2,2),(3,7),(0,4)]:
                        expected=sorted((max(s for s in av if lo<=t-s<=hi),t)
                                        for t in bv if any(lo<=t-s<=hi for s in av))
                        assert expand(predecessors(a,b,lo,hi))==expected,(a,b,lo,hi)
                    expected=sorted((s,min(t for t in bv if t>s)) for s in av if any(t>s for t in bv))
                    assert expand(successors(a,b))==expected


def test_last_definition_is_held_without_unrolling_large_finite_tail():
    from tilesight_for_tilelang.semantics.scheduling_plan.ws_dependency.series import predecessors
    pairs=predecessors(Series(0,1,1),Series(3,1,10**12))
    assert len(pairs)==1
    assert pairs[0]==(Series(0,0,10**12),Series(0,1,10**12))
