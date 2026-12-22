"""Recompute every new control with dense polygon intersections, independent voting and edge counts."""
from measure import *
JOBS=list(cases())
def verify_one(n):
    k=bm.drawing_key(n+'.jsonld')
    _,gs,gl=bm.load_gt(str(GT[k]))
    _,other,links=bm.load_space_graph(str(GT[k]),require_label=True)
    assert len(other)==len(gs) and all(p.equals_exact(q,0) for p,q in zip(gs,other))
    labs=[L.classes.index(fold_label(t,L.folding)) for t in gl]
    hall=L.classes.index('Corridor')
    g=np.asarray(gs,dtype=object);rows=[];prev=None
    hist=read(DEST/'trace'/(n+'.json'))
    for f,h in hist['sources'].items():assert sha(Path(f))==h
    for tag,h in hist['graphs'].items():assert sha(DEST/tag/(n+'.jsonld'))==h
    for r,(t,m,d) in enumerate(JOBS):
        file=d/(n+'.jsonld')
        _,ps,pe=bm.load_space_graph(str(file))
        items=bm.load_system_spaces(str(file))
        assert len(ps)==len(items) and all(s.equals_exact(t,0) for s,(t,_) in zip(ps,items))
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

def run():
    with ProcessPoolExecutor(5) as pool:allrows=list(pool.map(verify_one,names()))
    summary=[]
    for r,v in enumerate(additional()):
        stats=v['scores'];edges=stats['graph'];func=stats['function']
        rows=[z[r][0] for z in allrows]
        cm=sum(z[r][1] for z in allrows)
        assert cm.sum()==6383 and np.array_equal(cm,func['confusion_matrix'])
        for x in rows:
            for col in ['tp','fp','fn','unmatched_edges']:assert x[col]==edges['per_drawing'][x['drawing']][col]
        agg={k:sum(row[k] for row in rows) for k in rows[0] if k not in ('round','drawing')}
        a,b,c=[agg[k] for k in ('tp','fp','fn')]
        assert a+c==5992 and len(rows)==140 and agg['covered']==func['n_covered_gt']
        m=dict(task=v["task"],method=v["method"],**agg,coverage=agg['covered']/6383,accuracy=agg['correct']/6383,
               macro_f1=float((2*cm.diagonal()/(cm.sum(0)[:14]+cm.sum(1))).mean()),
               precision=a/(a+b),recall=a/(a+c),f1=2*a/(2*a+b+c))
        for key in ['precision','recall','f1']:assert abs(m[key]-edges['aggregate'][key])<1e-12
        for key in ['accuracy','macro_f1']:assert abs(m[key]-func['aggregate'][key])<1e-12

        summary.append(m)
    table(DEST/'independent_check.csv',summary)
    print('Verified',len(summary))
if __name__=='__main__':run()
