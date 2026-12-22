"""Independent verification and v3 matching sensitivity. Never retrain or call a model."""
from trial import *
from scripts import evaluate_benchmark as ev
from src.spatial.sagee.labels import LabelSpace
from collections import Counter
from contextlib import contextmanager
from concurrent.futures import ProcessPoolExecutor
@contextmanager
def rule(threshold):
    old=bm.match_to_gt
    def strict(preds,refs,min_iou=0.3):
        if not preds:return []
        if not refs:return [-1]*len(preds)
        ps=np.asarray(preds,dtype=object);gs=np.asarray(refs,dtype=object)
        a=sh.area(sh.intersection(ps[:,None],gs[None,:]))
        u=sh.area(ps)[:,None]+sh.area(gs)[None,:]-a
        iou=a/u
        return np.where(iou.max(axis=1)>=threshold,iou.argmax(axis=1),-1).tolist()
    try:
        if threshold:bm.match_to_gt=strict
        yield
    finally:bm.match_to_gt=old
def job(args):
    method,thr=args
    src={'CDT':B/'common/contour_CDT','old_flash':frozen(F),'old_qwen':frozen(Q),
         'new_initial':R/'trial_02/initial','new_final':R/'trial_02/final'}[method]
    key=str(thr) if thr else 'v3'
    run={'name':method,'dir':str(src)}
    args=run,'output/v3/gt',sorted(read(B/'common/manifest.json')['benchmark_keys'])
    lbl=LabelSpace.load('data/v3/cad2graph_sagee_gtc.labels.json')
    with rule(thr):
        z=dict(contour=ev.evaluate_contour(*args,thr or .3,raw=method=='CDT'))
        if method in ['old_flash','old_qwen']:
            z.update(function=ev.evaluate_type(*args,lbl,thr or .3),adjacency=ev.evaluate_topology(*args,thr or .3))
    for entry in z.values():assert entry['n_drawings']==140
    c=z['contour']['aggregate']
    assert c['n_gt']==6383
    if method!='old_qwen':
        config={'CDT':(0,'initial'),'old_flash':(0,'final'),'new_initial':(2,'initial'),'new_final':(2,'final')}[method]
        prior=read(R/f'trial_{config[0]:02}'/'score.json')[config[1]]
        assert abs(prior['strict'+str(int(thr*100)) if thr else 'coverage']-c['coverage'])<1e-12
        if not thr:assert all(np.isclose(c[k],prior[k]) for k in c)
    t=z.get('function',{}).get('aggregate',{})
    a=z.get('adjacency',{}).get('aggregate',{})
    if a:
        assert a['tp']+a['fn']==5992 and t['n_gt']==6383
        if not thr:
            model=F if method=='old_flash' else Q
            original=read(ARCHIVE/model/'CDT/scores.json')['e2e_task']['CDT|FullEvidence']
            assert original['confusion_matrix']==z['function']['confusion_matrix']
            assert original['topology']['aggregate']==a
    save(R/'sensitivity/matches'/(method+'_'+key+'.json'),z)
    return dict(method=method,match=key,covered=c['n_covered_gt'],coverage=c['coverage'],
               one_to_one=c['one_to_one'],matched_miou=c['miou_matched'],accuracy=t.get('accuracy'),
               macro_f1=t.get('macro_f1'),adjacency_f1=a.get('f1'))
def verify_sources():
    counts=Counter()
    hashes=read(R/'source_hashes.json')
    for k,h in hashes.items():assert sha(Path(k))==h
    for n in names():
        d=data(n)
        raw=Path('input_data/v3/svg')/(n+'.svg')
        pk=Path('input_data/v3/pickle')/(n+'.pkl')
        hashes[str(raw)]=sha(raw)
        hashes[str(pk)]=sha(pk)
        hashes[str(GT[drawing_key(n+'.svg')])]=sha(GT[drawing_key(n+'.svg')])
        if not d['walls']:
            counts['no_wall_drawings']+=1
            if pk.read_bytes() in [b'\x80\x04]\x94.',b'\x80\x05]\x94.']:counts['empty_pickle']+=1
            assert not d['initial'] and not d['flash']
        for st,old in [('initial',d['initial']),('final',d['flash'])]:
            for idx in [1,2]:
                p=R/f'trial_{idx:02}'/st/(n+'.jsonld')
                hashes[str(p)]=sha(p)
                ps=[g for g,_ in bm.load_system_spaces(str(p))]
                assert len(ps)>=len(old) and all(a.equals_exact(b,1e-6) for a,b in zip(ps,old))
                for i,g in enumerate(ps[len(old):],len(old)):
                    assert g.is_valid and g.area>0 and all(g.intersection(h).area<1 for h in ps[:i]),(idx,n,i)
                old=ps
    assert counts['no_wall_drawings']==40 and counts['empty_pickle']==21
    save(R/'verification.json',dict(checks=counts,hashes=hashes))
if __name__=='__main__':
    verify_sources()
    jobs=[(m,t) for m in ['CDT','old_flash','old_qwen','new_initial','new_final'] for t in [None,.3,.5,.7]]
    with ProcessPoolExecutor(5) as ex:rows=list(ex.map(job,jobs))
    table(R/'sensitivity/matching.csv',rows)
    print('all match checks completed',len(rows),flush=True)
