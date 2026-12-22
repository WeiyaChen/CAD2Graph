from rescore import *
from audit import table
import csv
def get(i):
    return json.load(gzip.open(OUT/'scores'/f'{i:02d}.json.gz','rt',encoding='utf8'))
def check(i):
    d=get(i)
    task,method,folder,raw=list(jobs())[i]
    assert (task,method,folder.as_posix(),raw)==(d['task'],d['method'],d['folder'],d['raw'])
    group=d['scores']
    threshold=d['threshold']
    assert threshold==(.7 if task=='shape' else .5)
    result=dict(id=i,task=task,method=method,threshold=threshold,coverage=None,matched_miou=None,accuracy=None,macro_f1=None,adjacency_f1=None,covered=None,correct=None,tp=None,fp=None,fn=None)
    rows=[]
    for key in KEYS:
        row=dict(result,**{'drawing':key})
        for metric in group:
            v=group[metric]['per_drawing'][key]
            if metric=='contour':
                row.update(coverage=v['coverage'],matched_miou=v['miou_matched'] if v['n_matched'] else None,covered=v['n_covered_gt'])
            if metric=='function':
                row.update(accuracy=v['accuracy'],correct=round(v['n_gt']*v['accuracy']),macro_f1=v['macro_f1'])
            if metric=='graph':
                row.update(adjacency_f1=v['f1'],tp=v['tp'],fp=v['fp'],fn=v['fn'])
        rows.append(row)
    for op,sc in group.items():
        a=sc['aggregate']
        if op=='contour':
            assert sum(r['covered'] for r in rows)==a['n_covered_gt']
            result.update(covered=a['n_covered_gt'],coverage=a['coverage'],matched_miou=a['miou_matched'] if a['n_matched'] else None)
        if op=='function':
            cm=np.array(sc['confusion_matrix'])
            f1=2*cm.diagonal()/(cm.sum(1)+cm.sum(0)[:14])
            assert cm.sum()==6383 and abs(a['macro_f1']-f1.mean())<1e-12
            assert cm.trace()==sum(r['correct'] for r in rows)==round(a['accuracy']*6383)
            result.update(accuracy=a['accuracy'],macro_f1=a['macro_f1'],correct=int(cm.trace()),covered=sc['n_covered_gt'],coverage=sc['n_covered_gt']/6383)
        if op=='graph':
            for k in ['tp','fp','fn']:assert sum(r[k] for r in rows)==a[k]
            assert abs(2*a['tp']/(2*a['tp']+a['fp']+a['fn'])-a['f1'])<1e-12
            result.update(tp=a['tp'],fp=a['fp'],fn=a['fn'],adjacency_f1=a['f1'])
    assert len(d['sha256'])==140
    for name,h in d['sha256'].items():assert sha(folder/name)==h
    return result,rows
def cross(n):
    # Independent dense IoU verification of both R8 tasks.
    key=bm.drawing_key(n+'.jsonld')
    _,refs,labs=bm.load_gt(str(GT[key]))
    out=[]
    for stage,thr in [('pre',.7),('post',.5)]:
        f=R8/stage/(n+'.jsonld')
        _,ps,edges=bm.load_space_graph(str(f))
        ps=np.array(ps,dtype=object)
        ref=np.array(refs,dtype=object)
        a=sh.area(sh.intersection(ps[:,None],ref[None,:]))
        u=sh.area(ps)[:,None]+sh.area(ref)[None,:]-a
        iou=a/u
        hits=np.where(iou.max(1)>thr,iou.argmax(1),-1)
        ix=np.flatnonzero(hits>=0)
        if stage=='pre':
            out.extend([len(set(hits[ix])),len(ix),float(iou[ix,hits[ix]].sum())])
        else:
            _,gg,ee=bm.load_space_graph(str(GT[key]),require_label=True)
            assert len(refs)==len(gg) and all(g.equals_exact(h,0) for g,h in zip(refs,gg))
            pairs=set();miss=0
            for x,y in edges:
                j,k=sorted([hits[x],hits[y]])
                if j<0:miss+=1
                elif j!=k:pairs.add((j,k))
            out.extend([len(set(hits[ix])),len(pairs&ee),len(pairs-ee)+miss,len(ee-pairs)])
    return out
if __name__=='__main__':
    ev.validate_sagee_provenance(dict(dir=str(B/'common/e2e_CDT_SAGEE'),name='CDT_SAGEE'),'output/v3/gt','data/v3/cad2graph_sagee_gtc.labels.json',('sample',),str(Path.cwd()),Path('data/v3/holdout_gtc'))
    for k,h in read(OUT/'controls.json')['hashes'].items():assert sha(Path(k))==h
    for k,h in read(ROOT/'audit.json')['gt_hashes'].items():assert sha(GT[k])==h
    assert len(list(jobs()))==62
    with ProcessPoolExecutor(4) as pool:
        results,rows=zip(*list(pool.map(check,range(62))))
        totals=np.sum(list(pool.map(cross,names())),0)
    print(totals)
    assert totals[0]==results[14]['covered'] and abs(totals[2]/totals[1]-results[14]['matched_miou'])<1e-10
    assert list(totals[3:])==[results[61][k] for k in ['covered','tp','fp','fn']]
    assert get(60)['scores']['graph']==get(61)['scores']['graph']
    for tag in ['fixed_CDT','fixed_VecFloorSeg','fixed_GT','shared_CDT','shared_VecFloorSeg']:
        counts={r['covered'] for r in results if r['task']==tag}
        assert len(counts)==1
    assert len(rows)==62 and all(len(r)==140 for r in rows)
    table(OUT/'summary.csv',results)
    table(OUT/'per_drawing.csv',[s for r in rows for s in r])
    print('verified', len(results),len(rows)*140)
