"""Read-only verification of graph files and provenance, plus new audit outputs. No new predictions."""
from run_adj import *
import csv
import r18
from collections import Counter
CODE=Path(__file__).parent
def path(r,n):return (R8 if r==8 else directory(r))/'post'/(n+'.jsonld')
def verify_one(n):
    k=bm.drawing_key(n+'.jsonld')
    _,gs,gl=bm.load_gt(str(GT[k]))
    _,other,links=bm.load_space_graph(str(GT[k]),require_label=True)
    assert len(other)==len(gs) and all(p.equals_exact(q,0) for p,q in zip(gs,other))
    labs=[L.classes.index(fold_label(t,L.folding)) for t in gl]
    hall=L.classes.index('Corridor')
    g=np.asarray(gs,dtype=object);rows=[];prev=None
    for r in range(8,19):
        file=path(r,n)
        _,ps,pe=bm.load_space_graph(str(file))
        items=bm.load_system_spaces(str(file))
        assert len(ps)==len(items) and all(s.equals_exact(t,0) for s,(t,_) in zip(ps,items))
        if r==17:prev=items
        if r==18:
            assert len(prev)==len(items) and all(s.equals_exact(t,0) and a==b for (s,a),(t,b) in zip(prev,items))
            assert r18.adjacency(dict(case=n),None,None)==pe
        p=np.asarray(ps,dtype=object)
        inter=sh.area(sh.intersection(p[:,None],g[None,:]))
        scores=inter/(sh.area(p)[:,None]+sh.area(g)[None,:]-inter)
        mp=np.where(scores.max(1)>.5,scores.argmax(1),-1)
        buckets=[Counter() for _ in gs];hit=set(mp)-{-1}
        for i,j in enumerate(mp):
            if j<0:continue
            if items[i][1]:
                t=fold_label(items[i][1][0],L.folding)
                if t!=bm.ABSTAIN:buckets[j][t if t in L.classes else bm.OUTSIDE]+=1
        cm=np.zeros((14,16),np.int64)
        for i,b in enumerate(buckets):
            cat=min(b,key=lambda t:(-b[t],t)) if b else None
            cm[labs[i],(L.classes.index(cat) if cat in L.classes else (14 if cat is None else 15))]+=1
        got=set();unmatched=0
        for x,y in pe:
            j,l=sorted([int(mp[x]),int(mp[y])])
            if j<0:unmatched+=1
            elif j!=l:got.add((j,l))
        miss=links-got
        row=dict(round=r,drawing=k,count=len(gs),regions=len(ps),covered=len(hit),correct=int(cm.trace()),
                tp=len(links&got),fp=len(got-links)+unmatched,fn=len(miss),unmatched_edges=unmatched,
                corridor_hit=sum(labs[j]==hall for j in hit),corridor_missing_edges=sum(any(j not in hit and labs[j]==hall for j in e) for e in miss),
                both_found_missed=sum(set(e)<=hit for e in miss))
        rows.append((row,cm))
    return rows
def write_csv(file,rows):
    import io
    stream=io.StringIO(newline='')
    w=csv.DictWriter(stream,fieldnames=list(rows[0]))
    w.writeheader();w.writerows(rows)
    if file.exists():assert file.read_bytes()==stream.getvalue().encode('utf-8-sig')
    else:file.write_bytes(stream.getvalue().encode('utf-8-sig'))
def verify():
    raw=read(ROOT/'audit.json')
    files={}
    for file,fld in [(ROOT/'manifest.json','project_dependencies'),(OUT/'manifest.json','dependencies'),(OUT/'controls.json','hashes'),(ROOT/'audit.json','raw_input_hashes')]:
        files.update(read(file)[fld])
    for k in KEYS:assert sha(GT[k])==raw['gt_hashes'][k]
    for k,h in files.items():assert sha(Path(k))==h,k
    reference=json.load(gzip.open(OUT/'scores/61.json.gz','rt',encoding='utf8'))
    assert reference['threshold']==.5
    for n,h in reference['sha256'].items():assert sha(R8/'post'/n)==h
    cv=Path('data/v3/sagee_gtc.cv.json')
    folds=read(directory(18)/'folds.json')
    assert sha(cv)==folds['split'] and folds['threshold']==.25==r18.CUT
    key_to_n={bm.drawing_key(n+'.jsonld'):n for n in names()}
    seen=set()
    for fold,spec in zip(folds['folds'],read(cv)['folds']):
        tr,te=set(fold['train']),set(fold['test'])
        assert te==set(spec['test_keys']) and len(tr)==112 and len(te)==28 and not tr&te and not seen&te
        assert set(KEYS)==tr|te and set(fold['sources'])==tr and set(fold['outputs'])==te
        for k in tr:assert fold['sources'][k]==sha(GT[k])
        for k in te:
            z=directory(18)/'oof'/(key_to_n[k]+'.json')
            assert read(z)['fold']==fold['fold']==spec['fold'] and sha(z)==fold['outputs'][k]
        seen|=te
    assert seen==set(KEYS)
    aggregates={}
    for r in range(9,19):
        frozen=read(directory(r)/'predictions.json')
        for name,h in frozen['sources'].items():assert sha(CODE/name)==h
        assert set(frozen['outputs'])==set(names())
        for n,h in frozen['outputs'].items():assert sha(path(r,n))==h
        aggregates[r]=read(directory(r)/'scores.json')
    print('hashes and split checks passed',len(files),flush=True)
    with ProcessPoolExecutor(4) as pool:allrows=list(pool.map(verify_one,names()))
    summary=[];detail=[]
    for r in range(8,19):
        stats=reference['scores'] if r==8 else aggregates[r]
        edges=stats['graph' if r==8 else 'edges']
        func=stats['function']
        rows=[z[r-8][0] for z in allrows]
        cm=sum(z[r-8][1] for z in allrows)
        assert cm.sum()==6383 and np.array_equal(cm,func['confusion_matrix'])
        for x in rows:
            for col in ['tp','fp','fn','unmatched_edges']:assert x[col]==edges['per_drawing'][x['drawing']][col]
        agg={k:sum(row[k] for row in rows) for k in rows[0] if k not in ('round','drawing')}
        a,b,c=[agg[k] for k in ('tp','fp','fn')]
        assert a+c==5992 and len(rows)==140 and agg['covered']==func['n_covered_gt']
        m=dict(round=r,attempt=r-8,**agg,coverage=agg['covered']/6383,accuracy=agg['correct']/6383,
               macro_f1=float((2*cm.diagonal()/(cm.sum(0)[:14]+cm.sum(1))).mean()),
               precision=a/(a+b),recall=a/(a+c),f1=2*a/(2*a+b+c))
        for key in ['precision','recall','f1']:assert abs(m[key]-edges['aggregate'][key])<1e-12
        for key in ['accuracy','macro_f1']:assert abs(m[key]-func['aggregate'][key])<1e-12
        if r>8:
            original=read(directory(r)/'metrics.json')
            assert all(abs(m[k]-v)<1e-12 for k,v in original.items() if k!='stop')
            assert original['stop']==(r==18)
        print(r,round(100*m['f1'],3),m['corridor_hit'],m['corridor_missing_edges'],m['both_found_missed'])
        summary.append(m);detail+=rows
    assert all(m['f1']<.5 for m in summary[:-1]) and .5<=summary[-1]['f1']<=.6
    write_csv(HERE/'summary.csv',summary)
    write_csv(HERE/'by_drawing.csv',detail)
    audit=dict(source_inputs=len(files),drawing_count=140,edges=5992,gt_nodes=6383,cv_split=sha(cv),cv_tested=len(seen),
        gt_hashes=raw['gt_hashes'],baselines={str(x):sha(x) for x in [ROOT/'manifest.json',OUT/'manifest.json',OUT/'scores/61.json.gz']},
        prior_files=files,verified=summary)
    if (HERE/'verification.json').exists():assert read(HERE/'verification.json')==audit
    else:save(HERE/'verification.json',audit)
if __name__=='__main__':verify()
