"""Replay R8 classification on fixed partitions, and the original edge builder on R8 nodes."""
from extra import restricted,normalized,ROOT,B,ARCHIVE,F,read,save,sha,names,load_system_spaces,Path,ProcessPoolExecutor
from r08 import Core
from recheck import polygons
from scripts import evaluate_benchmark as ev
from runner import L,bm,GT
from inputs import filename
import shapely as sh
import numpy as np
OUT=B/'tasks_20261221'
R8=ROOT/'round_08'
FAIR=B/'fairness_20261221'
FRONTS=('CDT','VecFloorSeg','GT')
KEYS=sorted(read(B/'common/manifest.json')['benchmark_keys'])
def fixed_path(front):
    return ARCHIVE/F/front/('type_FullEvidence' if front=='GT' else f'ablation_acd_off_{front}_FullEvidence')
def input_graph(front,n):
    return fixed_path(front)/(n+'.jsonld')
def build(n):
    # No reference graph or target labels in this function. DS-Flash supplies the
    # frozen pre-split polygons and fallback predictions on the same front.
    d=restricted(n)
    ann=normalized(d)
    hashes={str(filename(n)):sha(filename(n))}
    for front in FRONTS:
        p=input_graph(front,n)
        hashes[str(p)]=sha(p)
        rows=load_system_spaces(str(p))
        d['old']=rows
        c=Core(d)
        ps=[g for g,_ in rows]
        ts=[c.label(g,[(k,q) for k,q in ann if g.contains(q)]) for g in ps]
        g=polygons(ps,[],[])
        for t,node in zip(ts,g['@graph']):
            if t:node['@type'].append('bldg:'+t)
        dest=OUT/'fixed'/front/p.name
        save(dest,g)
        after=load_system_spaces(str(dest))
        assert len(after)==len(rows) and all(p.equals_exact(q,0) for (p,_),(q,_) in zip(rows,after))
    p=R8/'post'/(n+'.jsonld')
    hashes[str(p)]=sha(p)
    rows=load_system_spaces(str(p))
    graph=polygons([g for g,_ in rows],[ts[0] for _,ts in rows],d['doors'])
    dest=OUT/'fixed_edges'/p.name
    save(dest,graph)
    prior=read(p)['@graph']
    assert len(prior)==len(graph['@graph'])
    for a,b in zip(prior,graph['@graph']):
        for k in ['@id','@type','geo:asWKT']:assert a[k]==b[k],(n,k)
    return hashes
def score(job):
    op,path=job
    args=({'name':op,'dir':str(path)},'output/v3/gt',KEYS)
    if op=='edges':r=ev.evaluate_topology(*args,.3)
    elif op=='contour':r=ev.evaluate_contour(*args,.3,raw=False)
    else:r=ev.evaluate_type(*args,L,.3)
    assert set(r['per_drawing'])==set(KEYS) and r['n_drawings']==140
    return r
def main():
    assert not (OUT/'controls.json').exists()
    assert len(KEYS)==len(names())==140 and set(KEYS)==set(GT)
    for front in FRONTS:
        src=read(ARCHIVE/F/front/'manifest.json')['completed']
        for n in names():
            p=input_graph(front,n)
            assert sha(p)==src[n]['output_sha256'][p.relative_to(ARCHIVE/F/front).as_posix()]
    with ProcessPoolExecutor(4) as pool:
        hashes={}
        for x in pool.map(build,names()):hashes.update(x)
        print('fixed geometry, labels and upstream hashes checked',len(hashes),flush=True)
        jobs={f:('type',OUT/'fixed'/f) for f in FRONTS}
        jobs.update(old=('edges',OUT/'fixed_edges'),new=('edges',R8/'post'),post=('type',R8/'post'),pre=('contour',R8/'pre'),final=('contour',R8/'post'))
        result=dict(zip(jobs,pool.map(score,jobs.values())))
    result['hashes']=hashes
    verify=read(R8/'verified_post.json')
    assert result['new']==verify['adjacency'] and result['post']==verify['function']
    assert result['pre']==read(R8/'verified_pre.json')['contour'] and result['final']==verify['contour']
    for k in FRONTS:print(k,*(result[k]['aggregate'][t] for t in ['accuracy','macro_f1']))
    for k in ('old','new'):print(k,result[k]['aggregate'])
    save(OUT/'controls.json',result)
if __name__=='__main__':main()
