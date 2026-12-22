"""Use the same strict matcher as tasks_20261221 for every result. Recheck all frozen score inputs."""
from controls import *
from rescore import strict
import gzip,csv,json
TASK=B/'tasks_20261221'
Q='Qwen3.7-Plus'
def cases():
    for m in ['text','sage','cascade','norm','norm_sage','fixed_core']:
        yield 'fixed17',m,DEST/m
    for m in ['original','builder8']:
        yield 'edges17',m,DEST/m
    for r in [15,16,17]:
        yield 'graph17','R'+str(r),directory(r)/'post'
    for front in ['CDT','VecFloorSeg','GT']:
        for tag,m in [('DS',F),('QW',Q)]:
            p=ARCHIVE/m/front
            prior=B/'full_evidence_20261214'/m/front
            off='type_FullEvidence' if front=='GT' else f'ablation_acd_off_{front}_FullEvidence'
            yield front,tag+'_before_off',prior/off
            yield front,tag+'_off',p/off
            if front=='GT':continue
            yield front,tag+'_none',prior/f'e2e_{front}_FullEvidence'
            yield front,tag+'_labels',p/f'e2e_{front}_LabelsOnly'
            yield front,tag+'_on',p/f'e2e_{front}_FullEvidence'
def dump(p,r):
    p.parent.mkdir(parents=True,exist_ok=True)
    with gzip.open(p,'wt',encoding='utf8',compresslevel=4) as f:json.dump(r,f,allow_nan=False,ensure_ascii=False)
def unpack(p):
    with gzip.open(p,'rt',encoding='utf8') as f:return json.load(f)
def calc(job):
    task,model,folder=job
    path=DEST/'scores'/(task+'_'+model+'.json.gz')
    if path.exists():return
    args=({'name':model,'dir':str(folder)},str(Path('output/v3/gt')),KEYS)
    hashes={n:sha(folder/(n+'.jsonld')) for n in names()}
    old=bm.match_to_gt
    try:
        bm.match_to_gt=strict
        z={'function':ev.evaluate_type(*args,L,.5),'graph':ev.evaluate_topology(*args,.5),
           'contour':ev.evaluate_contour(*args,.5,raw=False)}
    finally:bm.match_to_gt=old
    assert all(sorted(m['per_drawing'])==KEYS for m in z.values())
    assert z['function']['aggregate']['n_gt']==6383 and z['function']['n_covered_gt']==z['contour']['aggregate']['n_covered_gt']
    g=z['graph']['aggregate']
    assert g['tp']+g['fn']==5992
    if task=='graph17':
        ref=read(directory(int(model[1:]))/'scores.json')
        assert ref['function']==z['function'] and ref['edges']==z['graph']
    dump(path,dict(task=task,method=model,folder=folder.as_posix(),comparison='>',threshold=.5,sha256=hashes,scores=z))
def existing():
    for ix in range(62):yield unpack(TASK/'scores'/f'{ix:02d}.json.gz')
def additional():
    for task,m,_ in cases():yield unpack(DEST/'scores'/(task+'_'+m+'.json.gz'))
def metrics(z):
    c=z.get('contour',{}).get('aggregate',{})
    a=z.get('function',{})
    b=a.get('aggregate',{})
    e=z.get('graph',{}).get('aggregate',{})
    covered=a.get('n_covered_gt',c.get('n_covered_gt'))
    return dict(covered=covered,coverage=covered/6383 if covered!=None else None,
                matched=c.get('n_matched'),miou=c.get('miou_matched') if c.get('n_matched') else None,
                correct=round(6383*b['accuracy']) if b else None,accuracy=b.get('accuracy'),macro_f1=b.get('macro_f1'),
                **{k:e.get(k) for k in ['tp','fp','fn','precision','recall','f1','unmatched_edges']})
def table(p,rows):
    with p.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def verify():
    rows=[];all_scores={}
    for v in [*existing(),*additional()]:
        z=v['scores'];t=v['task'];m=v['method'];d=Path(v['folder'])
        assert v['threshold']==(.7 if t=='shape' else .5) and v['comparison']=='>'
        assert len(v['sha256'])==140
        for name,h in v['sha256'].items():
            file=d/(name if name.endswith('.jsonld') else name+'.jsonld')
            assert sha(file)==h,file
        assert all(sorted(s['per_drawing'])==KEYS for s in z.values())
        a=metrics(z)
        rows.append(dict(task=t,method=m,iou=v['threshold'],**a))
        all_scores[t,m]=z
    assert len(all_scores)==len(rows)
    for front in ['CDT','VecFloorSeg','GT']:
        for tag,model in [('DS','DS-Flash'),('QW','Qwen3.7')]:
            off=all_scores[front,tag+'_off']
            assert off['function']==all_scores[front,tag+'_before_off']['function']
            assert off['function']==all_scores['fixed_'+front,'CAD2KG ('+model+')']['function']
            if front!='GT':
                on=all_scores[front,tag+'_on'];native=all_scores['e2e_'+front,'CAD2KG ('+model+')']
                assert on['function']==native['function'] and on['graph']==native['graph']
    for m in ['text','sage','cascade','norm','norm_sage','fixed_core']:
        z=all_scores['fixed17',m]
        assert z['contour']==all_scores['graph17','R17']['contour']
        assert z['graph']==all_scores['edges17','original']['graph']
    for t,m in [('edges17','original'),('edges17','builder8'),('graph17','R15'),('graph17','R16')]:
        assert all_scores[t,m]['function']==all_scores['graph17','R17']['function']
    table(DEST/'summary.csv',rows)
    print('Verified',len(rows),'conditions',len(rows)*len(KEYS),'rows')
    for a in rows[62:]:
        print(a['task'],a['method'],*[round(a[j]*100,2) for j in ['coverage','accuracy','macro_f1','f1']])
if __name__=='__main__':
    assert strict([sh.box(0,0,1,1)],[sh.box(0,0,2,1)])==[-1]
    with ProcessPoolExecutor(5) as pool:list(pool.map(calc,cases()))
    verify()
