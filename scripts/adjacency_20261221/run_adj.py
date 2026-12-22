"""Generate one candidate graph for every drawing before invoking original downstream scoring."""
from rescore import *
from circulation import prior,HERE,restricted
from runner import fold_label
import importlib,datetime,sys
def directory(r):return HERE/f'round_{r:02d}'
def source(i):return importlib.import_module(f'r{i:02d}')
def infer(job):
    r,n=job
    d=restricted(n);m=source(r)
    items=m.predict(d,prior(n))
    ps=[p for p,t in items];labels=[t for p,t in items]
    assert all(g.is_valid and g.geom_type=='Polygon' and g.area>0 for g in ps)
    if ps:
        a,b=sh.STRtree(ps).query(ps)
        assert all(ps[i].intersection(ps[j]).area<=1. for i,j in zip(a,b) if i<j),(r,n)
    links=m.adjacency(d,ps,labels)
    adj=[set() for _ in ps]
    for a,b in links:
        assert 0<=a<b<len(ps)
        adj[a].add(int(b));adj[b].add(int(a))
    graph=polygons(ps,[],[])
    for i,(node,t) in enumerate(zip(graph['@graph'],labels)):
        node['@type'].append('bldg:'+t)
        node['bot:adjacentZone']=[{'@id':f'inst:pred_{j}'} for j in sorted(adj[i])]
    return graph
def predict(job):
    r,n=job
    dest=directory(r)/'post'/(n+'.jsonld')
    output=infer(job)
    if dest.exists():assert output==read(dest),(n,'different output')
    else:save(dest,output)
    return n,sha(dest)
def scorestage(job):
    r,stage=job
    args=({'name':f'r{r:02d}','dir':str(directory(r)/'post')},'output/v3/gt',KEYS)
    prev=bm.match_to_gt
    try:
        bm.match_to_gt=strict
        if stage=='function':return ev.evaluate_type(*args,L,.5)
        if stage=='edges':return ev.evaluate_topology(*args,.5)
        if stage=='contour':return ev.evaluate_contour(*args,.5,raw=False)
    finally:bm.match_to_gt=prev
def run(r):
    assert 9<=r<=18
    folder=directory(r)
    if (folder/'metrics.json').exists():
        print(read(folder/'metrics.json'));return
    if r>9:assert not read(directory(r-1)/'metrics.json')['stop']
    (folder/'post').mkdir(parents=True,exist_ok=True)
    checks={p.name:sha(p) for p in Path(__file__).parent.glob('*.py')}
    with ProcessPoolExecutor(4) as pool:
        hashes=dict(pool.map(predict,[(r,n) for n in names()]))
        assert len(hashes)==len(list((folder/'post').glob('*.jsonld')))==140
        save(folder/'predictions.json',dict(sources=checks,outputs=hashes,description=source(r).__doc__))
        stages=['edges','function','contour']
        scores=dict(zip(stages,pool.map(scorestage,[(r,k) for k in stages])))
    assert all(set(v['per_drawing'])==set(KEYS) and v['n_drawings']==140 for v in scores.values())
    c=scores['contour']['aggregate'];f=scores['function'];a=f['aggregate'];e=scores['edges']['aggregate']
    assert c['n_gt']==a['n_gt']==6383 and c['n_covered_gt']==f['n_covered_gt']
    assert e['tp']+e['fn']==5992 and all(sha(Path(__file__).parent/k)==h for k,h in checks.items())
    row=dict(round=r,attempt=r-8,regions=c['n_sys'],covered=c['n_covered_gt'],coverage=c['coverage'],correct=round(a['accuracy']*6383),
             accuracy=a['accuracy'],macro_f1=a['macro_f1'],**e,stop=e['f1']>=.5 or r==18)
    save(folder/'scores.json',scores)
    save(folder/'metrics.json',row)
    print(row,flush=True)
if __name__=='__main__':run(int(sys.argv[1]))
