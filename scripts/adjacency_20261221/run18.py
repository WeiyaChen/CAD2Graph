"""Run once after rounds 9 to 17. Fit only on the training portion of each existing drawing split."""
import run_adj as ra
from run_adj import *
import r18
import numpy as np
def supply(n):
    d=restricted(n);d['case']=n
    return d
ra.restricted=supply
def drawing(n):return bm.drawing_key(n+'.jsonld')
def labeled(n,edges,forbidden):
    k=drawing(n)
    assert k not in forbidden
    _,ps,_=bm.load_space_graph(str(r18.graph(n)))
    _,gs,ge=bm.load_space_graph(str(GT[k]),require_label=True)
    mp=strict(ps,gs,.5)
    return np.array([int(tuple(sorted((mp[i],mp[j]))) in ge) for i,j in edges],np.uint8)
def fit_fold(job):
    fold,features=job
    import sklearn
    from sklearn.ensemble import RandomForestClassifier
    test=set(fold['test_keys'])
    train=set(KEYS)-test
    assert len(train)==112 and len(test)==28
    xs=[];ys=[]
    for n,edges,arr in features:
        if drawing(n) not in train:continue
        xs.append(arr)
        ys.append(labeled(n,edges,test))
    x=np.concatenate(xs);y=np.concatenate(ys)
    assert np.isfinite(x).all()
    model=RandomForestClassifier(n_estimators=180,max_features=.22,min_samples_leaf=3,n_jobs=1,random_state=20261221)
    model.fit(x,y)
    hashes={}
    for n,edges,arr in features:
        if drawing(n) not in test:continue
        preds=model.predict_proba(arr)[:,1] if len(edges) else []
        out=r18.DST/'oof'/(n+'.json')
        payload=dict(fold=fold['fold'],source=sha(r18.graph(n)),pairs=[[i,j,float(v)] for (i,j),v in zip(edges,preds)])
        if out.exists():assert read(out)==payload
        else:save(out,payload)
        hashes[drawing(n)]=sha(out)
    assert set(hashes)==test
    print('fold',fold['fold'],'train',len(train),'predicted',len(test),flush=True)
    return dict(fold=fold['fold'],train=sorted(train),test=sorted(test),sources={k:sha(GT[k]) for k in train},outputs=hashes,
                sklearn=sklearn.__version__,size=x.shape,positives=int(y.sum()))
def main():
    assert not read(directory(17)/'metrics.json')['stop']
    dst=directory(18)
    source=Path('data/v3/sagee_gtc.cv.json')
    folds=read(source)['folds']
    assert set(drawing(n) for n in names())==set(KEYS)
    assert sorted(k for f in folds for k in f['test_keys'])==sorted(KEYS)
    code={p.name:sha(p) for p in Path(__file__).parent.glob('*.py')}
    if not (dst/'folds.json').exists():
        (dst/'oof').mkdir(exist_ok=True,parents=True)
        with ProcessPoolExecutor(4) as pool:
            features=list(pool.map(r18.feature_batch,names()))
            print('features',len(features),sum(len(e) for n,e,a in features),flush=True)
            reports=list(pool.map(fit_fold,[(f,features) for f in folds]))
        assert all(sha(Path(__file__).parent/k)==h for k,h in code.items())
        save(dst/'folds.json',dict(folds=reports,split=sha(source),threshold=r18.CUT,code=code))
    assert read(dst/'folds.json')['split']==sha(source)
    run(18)
if __name__=='__main__':main()
