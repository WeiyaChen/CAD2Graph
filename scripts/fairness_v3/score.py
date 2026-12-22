"""Local evaluation only. Each branch uses the v3 evaluator including empty drawings."""
import csv,sys,numpy as np
from concurrent.futures import ProcessPoolExecutor
from pairs import B,BASE,GT,L,M,METHODS,CONTS,read,save,LabelSpace,evaluator,digest
from vlm import MODELS
KEYS=sorted(read(B/'common/manifest.json')['benchmark_keys'])
def score(path,keys=KEYS):
    assert len(keys)==len(set(keys))==len(list(path.glob('*.jsonld')))==140,path
    assert set(keys)=={evaluator.bm.drawing_key(str(f)) for f in path.glob('*.jsonld')}
    run=dict(name=path.name,dir=str(path))
    label=LabelSpace.load(str(L))
    assert label.n_class==14
    results=dict(contour=evaluator.evaluate_contour(run,str(GT),keys,0.3,raw=False),
                 type=evaluator.evaluate_type(run,str(GT),keys,label,0.3),
                 topology=evaluator.evaluate_topology(run,str(GT),keys,0.3))
    for d in results.values():assert sorted(d['per_drawing'])==keys and d['n_drawings']==140
    t=results['type']
    c=results['contour']['aggregate']
    a=results['topology']['aggregate']
    cm=np.array(t['confusion_matrix'])
    assert cm.sum()==c['n_gt']==t['aggregate']['n_gt']==6383 and c['n_covered_gt']==t['n_covered_gt']
    assert a['tp']+a['fn']==5992 and int(cm.trace())==round(6383*t['aggregate']['accuracy'])
    assert np.isclose(np.mean(2*np.diag(cm)/(cm.sum(1)+cm[:,:14].sum(0))),t['aggregate']['macro_f1'])
    assert np.isclose(2*a['tp']/(2*a['tp']+a['fn']+a['fp']),a['f1'])
    return results
def summary(z):
    c,t,a=[z[k]['aggregate'] for k in ['contour','type','topology']]
    return dict(regions=c['n_sys'],covered=c['n_covered_gt'],coverage=c['coverage'],matched=c['n_matched'],
                miou=c['miou_matched'] if c['n_matched'] else None,correct=round(t['accuracy']*6383),
                accuracy=t['accuracy'],macro_f1=t['macro_f1'],adjacency_f1=a['f1'],tp=a['tp'],fp=a['fp'],fn=a['fn'])
def css(job):
    c,m,mode=job
    dest=BASE/'paired'/c
    key=m+'_'+mode
    z=score(dest/key)
    if m in M and mode!='dict':
        f=B/'anchored_evidence_20261214'/M[m]/c/'scores.json'
        ref=read(f)['acd_ablation' if mode=='off' else 'e2e_task'][c+'|FullEvidence']
    elif m in ('Text','SAGEE') and mode=='off':
        ref=read(B/'common/scores.json')['e2e_task'][c+'|'+('TextMatching' if m=='Text' else 'SAGEE')]
    elif m=='Cascade' and c=='CDT' and mode=='off':
        ref=read(B/'text_sagee/scores.json')['e2e_task']['CDT|TextSAGEE']
    else:ref=None
    save(dest/'scores'/(key+'.json'),z)
    if ref:
        assert ref['confusion_matrix']==z['type']['confusion_matrix'],(job,'cm')
        assert ref['topology']['aggregate']==z['topology']['aggregate'],(job,'adj')
        assert ref['breakdown']['n_covered']==z['type']['n_covered_gt'],(job,'coverage')
    traces=[read(f)['methods'][m] for f in (dest/'trace').glob('*.json')]
    assert len(traces)==140
    return dict(front=c,method=m,css=mode,verified_historical=bool(ref),split=sum(t[mode]['split'] for t in traces),
                children=sum(t[mode]['children'] for t in traces),**summary(z))
def table(p,rows):
    with p.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
def paired():
    jobs=[(c,m,b) for c in CONTS for m in METHODS for b in ['off','native','dict']]
    with ProcessPoolExecutor(max_workers=5) as pool:rows=list(pool.map(css,jobs))
    for c in CONTS:
        for b in ['dict','off']:
            subset=[r for r in rows if r['front']==c and r['css']==b]
            for field in ['regions','covered','matched','miou','tp','fp','fn','split','children']:
                assert len({r[field] for r in subset})==1,(c,b,field)
        for m in ['Text','Cascade','SAGEE']:
            a,b=[read(BASE/'paired'/c/'scores'/(m+'_'+k+'.json')) for k in ('native','off' if m=='SAGEE' else 'dict')]
            assert a==b,(c,m)
    table(BASE/'css.csv',rows)
    for r in rows:print(r['front'],r['method'],r['css'],r['split'],r['correct'],*[round(100*r[k],2) for k in ['coverage','accuracy','macro_f1','adjacency_f1']])
if __name__=='__main__':paired()
