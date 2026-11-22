from types import SimpleNamespace
import pytest
from tilesight_for_tilelang.frontend.dependency.ws.progress import publication_cursors


@pytest.mark.parametrize('tasks',[1,7,8192])
def test_sparse_wait_tracks_publications_not_wait_count(tasks):
    def row(e,order,inner=()):
        return dict(event_ref=e,loop_ref='task',first=0,step=1,count=tasks,
                    source_ordinal=order,execution_order=(order,),inner_bindings=inner)
    arrivals=[row('release',i,(('k',i),)) for i in range(32)]
    wait=row('wait',32)
    p=SimpleNamespace(loops={'task':{'event_refs':['release','wait']}},
                      event_placements={'release':{'source_ordinal':0},'wait':{'source_ordinal':32}})
    rows=publication_cursors(arrivals,[wait],p)
    assert len(rows)==1
    assert rows[0]['publications_before']==dict(first=32,step=32 if tasks>1 else 0,count=tasks)


def test_prefix_and_suffix_cursor_counts_only_preceding_publications():
    def once(e,o):return dict(event_ref=e,loop_ref=None,first=0,step=1,count=1,source_ordinal=o)
    p=SimpleNamespace(loops={},event_placements={})
    result=publication_cursors([once('a',1),once('b',3)],[once('w0',0),once('w1',2),once('w2',4)],p)
    assert [r['publications_before']['first'] for r in result]==[0,1,2]
