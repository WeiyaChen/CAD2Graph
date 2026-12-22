"""Rebuild native v3 confusion and edge counts independently from stored graphs."""
import csv,sys,hashlib,json
from collections import Counter,defaultdict
import numpy as np
import shapely as sh
from pathlib import Path
from src.experiment.bench_metrics import drawing_key
from extract import BASE
def load(p): return json.loads(p.read_text('utf8'))
def graph(path):
    rows=[]
    for n in load(path)['@graph']:
        types=n.get('@type',[])
        if isinstance(types,str): types=[types]
        if 'bot:Space' not in types:continue
        label=next((s.split(':',1)[1] for s in types if s.startswith('bldg:')),None)
        if not label:continue
        w=n.get('geo:asWKT')
        p=sh.from_wkt(w if isinstance(w,str) else w['@value'])
        if p.geom_type!='Polygon' or p.is_empty: continue
        rows.append((n['@id'],p,label,n.get('bot:adjacentZone',[])))
    ids={item[0]:i for i,item in enumerate(rows)}
    edges=set()
    for i,(_,_,_,adj) in enumerate(rows):
        for ref in adj:
            j=ids.get(ref if isinstance(ref,str) else ref['@id'])
            if j!=None and i!=j: edges.add(tuple(sorted((i,j))))
    return [p for _,p,_,_ in rows],[label for _,_,label,_ in rows],edges
def verify(m):
    labels=load(Path('data/v3/cad2graph_sagee_gtc.labels.json'))
    cls=labels['classes']
    fold=labels['folding']
    gt={drawing_key(str(p)):p for p in Path('output/v3/gt').glob('*.jsonld')}
    saved=load(BASE/(m+'_scores.json'))
    cm=np.zeros((14,16),int)
    ious=[]
    tp=fp=fn=covered=0
    trace=[]
    for row in load(BASE/'images.json'):
        key=row['key']
        gp,gl,ge=graph(gt[key])
        sp,sl,se=graph(BASE/(m+'_graphs')/(row['name']+'.jsonld'))
        assert all(p.is_valid and not p.is_empty for p in sp)
        pred=defaultdict(list)
        match={}
        for i,p in enumerate(sp):
            inter=sh.area(sh.intersection(gp,p))
            ratios=inter/(sh.area(gp)+p.area-inter)
            if np.max(ratios)>=.3: j=int(np.argmax(ratios))
            else:
                contained=np.flatnonzero(sh.contains(gp,p.centroid))
                if len(contained)==0:continue
                j=int(contained[0])
            match[i]=j
            ious.append(ratios[j])
            pred[j].append(sl[i] if sl[i] in cls else '<空间外>')
        covered+=len(pred)
        good=0
        for j,label in enumerate(gl):
            g=cls.index(fold.get(label,label))
            if j in pred:
                counts=Counter(pred[j])
                vote=min(counts,key=lambda a:(-counts[a],a))
                y=cls.index(vote) if vote in cls else 15
            else:y=14
            cm[g,y]+=1
            good+=int(g==y)
        pe=set()
        for i,j in se:
            if i not in match or j not in match:fp+=1
            elif match[i]!=match[j]:pe.add(tuple(sorted([match[i],match[j]])))
        tp+=len(pe&ge)
        fp+=len(pe-ge)
        fn+=len(ge-pe)
        trace.append(dict(key=key,n_gt=len(gl),n_sys=len(sp),covered=len(pred),correct=good,
                          gt_edges=len(ge),output_edges=len(se),true_positive_edges=len(pe&ge) if 'adjacency' in saved else ''))
    assert np.array_equal(cm,saved['function']['confusion_matrix'])
    s=saved['summary']
    assert len(trace)==140 and cm.sum()==6383 and tp+fn==5992
    assert covered==s['n_covered_gt'] and len(ious)==s['n_matched']
    assert np.isclose(np.mean(ious) if ious else 0,s['miou_matched'])
    assert np.isclose(np.trace(cm)/6383,s['accuracy'])
    assert np.isclose(np.mean(2*np.diag(cm)/(cm.sum(1)+cm[:,:14].sum(0))),s['macro_f1'])
    if 'adjacency' in saved: assert [tp,fp,fn]==[s['adjacency'][k] for k in ('tp','fp','fn')]
    with (BASE/(m+'_per_drawing.csv')).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=trace[0].keys())
        w.writeheader()
        w.writerows(trace)
    print(m,'verified',len(trace),'drawings,',covered,'covered,',int(np.trace(cm)),'correct')
if __name__=='__main__':
    for m in sys.argv[1:]:verify(m)
