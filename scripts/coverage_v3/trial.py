"""Development-set stopping rule. No score-based per-drawing selection."""
from prepare import *
import csv,sys,datetime,math
import numpy as np
from src.experiment import bench_metrics as bm
from scripts.evaluate_benchmark import _pool_contour
from native import first
GT={drawing_key(str(p)):p for p in Path('output/v3/gt').glob('*.jsonld')}
def table(p,rows):
    with p.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def gt(n):return bm.load_gt(str(GT[drawing_key(n+'.jsonld')]))[1]
def metrics(ps,ref):
    z=bm.contour_metrics(ps,ref,.3)
    v=np.array(ps,dtype=object)
    a=np.array(ref,dtype=object)
    if len(v):
        try:
            inter=sh.area(sh.intersection(v[:,None],a[None,:]))
            iou=inter/(sh.area(v)[:,None]+sh.area(a)[None,:]-inter)
        except sh.errors.GEOSException:
            iou=np.zeros((len(v),len(a)))
            for i,p in enumerate(v):
                for j,g in enumerate(a):
                    try:
                        overlap=p.intersection(g).area
                        iou[i,j]=overlap/(p.area+g.area-overlap)
                    except sh.errors.GEOSException:pass
    else:iou=np.empty((0,len(a)))
    for cutoff in (.3,.5,.7):
        z['strict'+str(int(100*cutoff))]=len(set(iou.argmax(1)[iou.max(1)>=cutoff]))
    return z
def pool(rows):
    a=_pool_contour(rows)
    for k in ['strict30','strict50','strict70']:
        a[k]=sum(r[k] for r in rows)/a['n_gt']
    return a
def write_graph(file,ps):
    save(file,{'@graph':[{'@id':f'inst:space_{i}','@type':['bot:Space'],'geo:asWKT':g.wkt} for i,g in enumerate(ps)]})
def process(job):
    idx,name=job
    d=data(name)
    if idx==0:before,after=d['initial'],d['flash']
    elif idx==1:before,after=first(d)
    else:
        from variants import predict
        before,after=predict(idx,d)
    p=R/f'trial_{idx:02}'
    if idx:
        write_graph(p/'initial'/(name+'.jsonld'),before)
        write_graph(p/'final'/(name+'.jsonld'),after)
    ref=gt(name)
    return dict(name=name,wall_count=len(d['walls']),initial=metrics(before,ref),final=metrics(after,ref))
def trial(idx,ex):
    assert 0<=idx<=20
    p=R/f'trial_{idx:02}'
    if (p/'score.json').exists():return read(p/'score.json')
    if idx:
        prev=read(R/f'trial_{idx-1:02}'/'score.json')
        assert not prev['stop']
    p.mkdir(exist_ok=True,parents=True)
    rows=list(ex.map(process,[(idx,n) for n in names()]))
    assert len(rows)==140
    group={}
    for stage in ['initial','final']:
        group[stage]=pool([x[stage] for x in rows])
        assert group[stage]['n_gt']==6383
        table(p/(stage+'.csv'),[dict(name=x['name'],wall_count=x['wall_count'],**x[stage]) for x in rows])
        for label,has in [('empty',False),('nonempty',True)]:
            group[stage+'_'+label]=pool([x[stage] for x in rows if bool(x['wall_count'])==has])
    if idx==0:
        assert group['initial']['n_covered_gt']==2461 and group['final']['n_covered_gt']==3141
    group['stop']=group['final']['n_covered_gt']>=math.ceil(.6*6383)
    group['round']=idx
    group['utc']=datetime.datetime.now(datetime.timezone.utc).isoformat()
    save(p/'score.json',group)
    return group
if __name__=='__main__':
    with ProcessPoolExecutor(6) as ex:
        for idx in map(int,sys.argv[1:]):
            a=trial(idx,ex)
            print(idx,{k:a[k] for k in ['initial','final','stop']},flush=True)
            if a['stop']:break
