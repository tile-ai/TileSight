"""Protocol generation ranks versus a finite chronological oracle."""
import random
import pytest
from tilesight_for_tilelang.frontend.dependency.ws.strands import ordered_rows
from tilesight_for_tilelang.frontend.dependency.ws.normalize import Pending


def test_ordered_ranks_match_occurrence_oracle():
    rng = random.Random(101)
    for _ in range(300):
        rows = [dict(event_ref=str(i), source_ordinal=i, first=rng.randrange(5),
                     step=rng.randrange(1,7), count=rng.randrange(1,15)) for i in range(rng.randrange(1,6))]
        expected = sorted((r['first']+j*r['step'],r['source_ordinal'])
                          for r in rows for j in range(r['count']))
        actual = {}
        for row, rank in ordered_rows(rows):
            for j in range(row['count']):
                point=(row['first']+j*row['step'],row['source_ordinal'])
                assert point not in actual
                actual[point]=rank['first']+j*rank['step']
        assert actual == {point:i for i,point in enumerate(expected)}


def test_two_arrivals_per_round_and_skip_zero_stay_compact():
    for n in (64,8192,1000000):
        rows=[dict(event_ref='a',source_ordinal=1,first=1,step=1,count=n-1),
              dict(event_ref='b',source_ordinal=2,first=0,step=1,count=n)]
        result=ordered_rows(rows)
        assert len(result)==3
        assert sum(rank['count'] for _,rank in result)==2*n-1
        for row,rank in result:
            assert rank['first']==(2*row['first']-1 if row['event_ref']=='a' else 2*row['first'])
            if rank['count']>1:assert rank['step']==2


def test_same_instruction_duplicate_visit_is_not_an_extra_generation():
    row=dict(event_ref='a',source_ordinal=1,first=0,step=1,count=10)
    with pytest.raises(Pending,match='occurrence_order'):
        ordered_rows([row,row])
