"""Independent matching, voting and adjacency checks from stored geometry, without API access."""
from collections import Counter,defaultdict
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np,shapely as sh,json,sys,hashlib,csv
from src.experiment.bench_metrics import drawing_key
from vlm import BASE,MODELS,read,sha,save
L=read(Path('data/v3/cad2graph_sagee_gtc.labels.json'))
CLS=L['classes']
FOLD=L['folding']
GT={drawing_key(str(p)):p for p in Path('output/v3/gt').glob('*.jsonld')}
KEYS=set(read(BASE.parent/'common/manifest.json')['benchmark_keys'])
def parse(p,gt=False):
    ids=[];polys=[];labels=[];links=[]
    for n in read(p)['@graph']:
        types=n.get('@type',[])
        if isinstance(types,str):types=[types]
        if 'bot:Space' not in types:continue
        label=next((s[5:] for s in types if s.startswith('bldg:')),None)
        if gt and not label:continue
        w=n.get('geo:asWKT')
        if not w:continue
        poly=sh.from_wkt(w if isinstance(w,str) else w['@value'])
        if poly.is_empty or poly.geom_type!='Polygon':continue
        ids.append(n['@id'])
        polys.append(poly)
        labels.append(FOLD.get(label,label))
        links.append(n.get('bot:adjacentZone') or [])
    index={k:i for i,k in enumerate(ids)}
    edges=set()
    for i,row in enumerate(links):
        for ref in row:
            j=index.get(ref if isinstance(ref,str) else ref['@id'])
            if j is not None and j!=i:edges.add(tuple(sorted((i,j))))
    return ids,polys,labels,edges
def case(p):
    key=drawing_key(str(p))
    gi,gp,gl,ge=parse(GT[key],True)
    si,sp,sl,se=parse(p)
    index={k:i for i,k in enumerate(gi)}
    mapped={}
    ious=[]
    votes=defaultdict(list)
    bounds=sh.bounds(gp)
    for i,poly in enumerate(sp):
        x,y,u,v=poly.bounds
        candidates=np.flatnonzero((bounds[:,0]<u)&(bounds[:,1]<v)&(bounds[:,2]>x)&(bounds[:,3]>y))
        if not len(candidates):continue
        sub=[gp[j] for j in candidates]
        inter=sh.area(sh.intersection(sub,poly))
        ratios=inter/(sh.area(sub)+poly.area-inter)
        if ratios.max()>=0.3:
            loc=int(np.argmax(ratios))
        else:
            inside=np.flatnonzero(sh.contains(sub,poly.centroid))
            if not len(inside):continue
            loc=inside[0]
        j=candidates[loc]
        ious.append(float(ratios[loc]))
        votes[j].append(sl[i])
        same=index.get(si[i])
        mapped[i]=same if same in candidates and ratios[list(candidates).index(same)]>=.999999 else j
    cm=np.zeros((14,16),int)
    for j,label in enumerate(gl):
        counts=Counter(v if v in CLS else '<空间外>' for v in votes.get(j,[]) if v)
        label2=min(counts,key=lambda k:(-counts[k],k)) if counts else None
        cm[CLS.index(label),CLS.index(label2) if label2 in CLS else (14 if label2 is None else 15)]+=1
    pe=set();unmatched=0
    for a,b in se:
        if a not in mapped or b not in mapped:unmatched+=1
        elif mapped[a]!=mapped[b]:pe.add(tuple(sorted([mapped[a],mapped[b]])))
    return cm,dict(key=key,n_gt=len(gl),n_sys=len(sp),covered=len(votes),matches=len(ious),iou_sum=sum(ious),
                  correct=int(cm.trace()),tp=len(ge&pe),fp=len(pe-ge)+unmatched,fn=len(ge-pe),sha256=sha(p.read_bytes()))
def check(job):
    path,score_path,tag=job
    files=sorted(path.glob('*.jsonld'))
    saved=read(score_path)
    cm=np.zeros((14,16),int)
    rows=[]
    for p in files:
        delta,row=case(p)
        cm+=delta
        rows.append(row)
    assert len(files)==140 and {r['key'] for r in rows}==KEYS
    def total(k):return sum(r[k] for r in rows)
    c=saved['contour']['aggregate']
    assert c['n_sys']==total('n_sys') and c['n_matched']==total('matches') and c['n_covered_gt']==total('covered'),tag
    assert abs(total('iou_sum')/max(1,total('matches'))-c['miou_matched'])<1e-9,tag
    assert cm.sum()==6383 and np.array_equal(cm,saved['type']['confusion_matrix']),tag
    assert abs(np.mean(2*np.diag(cm)/(cm.sum(1)+cm[:,:14].sum(0)))-saved['type']['aggregate']['macro_f1'])<1e-10
    assert total('tp')+total('fn')==5992
    for k in ['tp','fp','fn']:assert total(k)==saved['topology']['aggregate'][k],(tag,k,total(k))
    dest=BASE/'verified'/(tag+'.csv')
    dest.parent.mkdir(exist_ok=True)
    with dest.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return tag
if __name__=='__main__':
    jobs=[]
    if 'css' in sys.argv:
        for p in (BASE/'paired').glob('*/scores/*.json'):
            jobs.append((p.parent.parent/p.stem,p,p.parent.parent.name+'_'+p.stem))
        assert len(jobs)==30
    if 'direct' in sys.argv:
        for m in MODELS:
            for sub,s in [('adapted','enhanced'),('graphs','strict')]:
                jobs.append((BASE/m/sub,BASE/m/(s+'_scores.json'),m+'_'+s))
    for m in ['historical']+MODELS:
        if m in sys.argv or ('direct' in sys.argv and m!='historical'):
            d=BASE/'hybrid'/m
            for b in ['off','on','retained']:jobs.append((d/b,d/(b+'_scores.json'),'hybrid_'+m+'_'+b))
    if '--retained-only' in sys.argv:jobs=[j for j in jobs if j[2].endswith('_retained')]
    with ProcessPoolExecutor(max_workers=5) as pool:
        for tag in pool.map(check,jobs):print('verified',tag,flush=True)
