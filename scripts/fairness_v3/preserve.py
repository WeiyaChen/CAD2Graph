"""Restore only previously predicted links lost between two still-intact parents.
No new adjacency inference. Never mutate either input or use GT for this operation.
"""
import sys
from pairs import BASE,read,save,spaces,geometry,edges
from score import score,summary,table
from audit import undirected
from vlm import MODELS
def preserve(tag):
    root=BASE/'hybrid'/tag
    rows=[]
    for f in sorted((root/'on').glob('*.jsonld')):
        old=read(root/'off'/f.name)
        new=read(f)
        a,b=geometry(old),geometry(new)
        intact=a.keys()&b.keys()
        assert all(a[i]==b[i] for i in intact)
        old_edges=edges(old)
        new_edges=edges(new)
        before={(i,j) for i in intact for j in old_edges[i] if j in intact and i!=j}
        after={(i,j) for i in intact for j in new_edges[i] if j in intact and i!=j}
        assert not undirected(after)-undirected(before)
        lost=undirected(before)-undirected(after)
        nodes=spaces(new)
        for i,j in sorted(before-after):
            if tuple(sorted((i,j))) in lost:
                nodes[i].setdefault('bot:adjacentZone',[]).append({'@id':j})
        actual=edges(new)
        assert undirected({(i,j) for i in intact for j in actual[i] if j in intact and i!=j})==undirected(before)
        assert all(new_edges[i]==actual[i] for i in b.keys()-intact)
        save(root/'retained'/f.name,new)
        rows.append(dict(drawing=f.stem,restored=len(lost)))
    assert len(rows)==140
    table(root/'retained_edges.csv',rows)
    base=read(root/'on_scores.json')
    check=score(root/'retained')
    assert base['type']==check['type'] and base['contour']==check['contour']
    save(root/'retained_scores.json',check)
    r=dict(setting=tag,restored=sum(row['restored'] for row in rows),**summary(check))
    table(root/'retained.csv',[r])
    print(r,flush=True)
if __name__=='__main__':
    for tag in sys.argv[1:]:preserve(tag)
