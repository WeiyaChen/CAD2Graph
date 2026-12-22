"""Stop at the first joint success. Score only after prediction, no GT passed to methods."""
import csv,sys,importlib,datetime,gzip,math,collections
from inputs import *
from src.experiment import bench_metrics as bm
from src.spatial.sagee.labels import LabelSpace, fold_label
from scripts.evaluate_benchmark import _pool_contour
GT={bm.drawing_key(str(p)):p for p in Path('output/v3/gt').glob('*.jsonld')}
L=LabelSpace.load('data/v3/cad2graph_sagee_gtc.labels.json')
def match(ps,refs):
    gs=np.array(refs,dtype=object)
    ps=np.array(ps,dtype=object)
    iou=np.zeros((len(ps),len(refs)))
    i,j=sh.STRtree(gs).query(ps)
    a=sh.area(sh.intersection(ps[i],gs[j]))
    iou[i,j]=a/(sh.area(ps[i])+sh.area(gs[j])-a)
    ix=iou.argmax(axis=1)
    best=iou.max(axis=1)
    fall=np.flatnonzero(best<.3)
    if len(fall):
        contained=sh.contains(gs[None,:],sh.centroid(ps[fall])[:,None])
        ix[fall]=np.where(contained.any(1),contained.argmax(1),-1)
    scores=iou[np.arange(len(ps)),ix]
    matched=ix>=0
    ct=collections.Counter(ix[matched])
    z=dict(n_sys=len(ps),n_gt=len(gs),n_matched=int(matched.sum()),n_covered_gt=len(ct),
           miou_matched=float(scores[matched].mean()) if matched.any() else 0.,
           one_to_one=sum(1 for i,j in enumerate(ix) if j>=0 and scores[i]>=.5 and ct[j]==1)/len(gs),
           area_mae_m2=float(np.mean(np.abs(sh.area(ps[matched])-sh.area(gs[ix[matched]])))/1e6) if matched.any() else 0.,
           strict50=len(set(ix[best>=.5])),strict30=len(set(ix[best>=.3])))
    return z,ix
def assess(entry):
    name,pre,post=entry
    key=bm.drawing_key(name+'.jsonld')
    ids,refs,labels=bm.load_gt(str(GT[key]))
    a,_=match(pre,refs)
    b,ix=match([p for p,t in post],refs)
    pred=collections.defaultdict(list)
    for j,(_,t) in zip(ix,post):
        if j<0:continue
        cat=fold_label(t,L.folding) if t else bm.ABSTAIN
        if cat!=bm.ABSTAIN and cat not in L.index_of:cat=bm.OUTSIDE
        pred[j].append(cat)
    pairs=collections.Counter((fold_label(g,L.folding),bm.vote(pred[j])) for j,g in enumerate(labels))
    cm=bm.type_confusion(pairs,L.classes,L.index_of)
    return dict(key=key,pre=a,post=b,correct=int(cm.trace()),cm=cm.tolist())
def export(ps):
    return [sh.to_wkt(p,rounding_precision=-1) for p in ps]
def process(job):
    i,n,folder=job
    d=load(n)
    method=importlib.import_module('r%02d'%i)
    pre,post=method.predict(d)
    out=dict(pre=export(pre),post=export([g for g,t in post]),types=[t for g,t in post])
    with gzip.open(folder/'predictions'/(n+'.json.gz'),'wt',encoding='utf8') as f:json.dump(out,f)
    return assess((n,list(sh.from_wkt(out['pre'])),list(zip(sh.from_wkt(out['post']),out['types']))))
def run(i,pool):
    folder=ROOT/f'round_{i:02d}'
    if (folder/'scores.json').exists():return read(folder/'scores.json')
    assert 1<=i<=20
    if i>1:assert not read(ROOT/f'round_{i-1:02d}/scores.json')['stop']
    (folder/'predictions').mkdir(exist_ok=True,parents=True)
    rows=list(pool.map(process,[(i,n,folder) for n in names()]))
    assert len(rows)==len(set(x['key'] for x in rows))==140
    cm=np.sum([x['cm'] for x in rows],0)
    assert cm.sum()==6383
    metrics=bm.metrics_from_cm(cm)
    def aggregate(k):
        z=_pool_contour([r[k] for r in rows])
        for key in ['strict50','strict30']:z[key]=sum(r[k][key] for r in rows)/6383
        return z
    pre=aggregate('pre');post=aggregate('post')
    correct=int(cm.trace())
    assert abs(correct/6383-metrics['accuracy'])<1e-10
    stop=min(correct,pre['n_covered_gt'],post['n_covered_gt'])>=4469
    z=dict(round=i,description=importlib.import_module('r%02d'%i).__doc__,pre=pre,post=post,correct=correct,
           accuracy=metrics['accuracy'],macro_f1=metrics['macro_f1'],conditional=correct/post['n_covered_gt'],
           stop=stop,cm=cm.tolist(),files={p.name:sha(p) for p in Path(__file__).parent.glob('*.py')},utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
    save(folder/'detail.json',rows)
    save(folder/'scores.json',z)
    return z
if __name__=='__main__':
    with ProcessPoolExecutor(6) as ex:
        for i in map(int,sys.argv[1:]):
            z=run(i,ex)
            print(i,[(k,*[round(z[k][j]*100,2) for j in ['coverage','miou_matched','strict50','one_to_one']],z[k]['n_sys']) for k in ['pre','post']],z['correct'],[round(z[k]*100,2) for k in ['accuracy','conditional','macro_f1']],z['stop'],flush=True)
            if z['stop']:break
