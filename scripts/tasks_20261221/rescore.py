"""Per-task scoring of frozen graphs. Run from CAD2Graph. All edits to the matcher are process-local."""
from fixed import *
import sys,gzip,json
from collections import Counter
from pathlib import Path
import hashlib
UP=B/'full_evidence_20261214'
EXT=B/'extended_20261219'
Q='Qwen3.7-Plus'
controls={'Text':'TextMatching','SAGEE':'SAGE-E','Cascade':'TextMatching + SAGE-E','Flash':'CAD2KG (DS-Flash)','Qwen':'CAD2KG (Qwen3.7)'}
def jobs():
    for front in FRONTS[:2]:yield 'shape',front,B/'common'/('contour_'+front),True
    for sub,method in [('r2g','R2G'),('dfp','DeepFloorplan (replica)'),('vlm','FloorplanVLM (replica)')]:
        yield 'shape',method,EXT/(sub+'_graphs'),False
    for sub,model in [('historical','Qwen3.7 original'),(Q,'Qwen3.7 revised'),('GLM-4.6V','GLM-4.6V revised')]:
        direct=B/'direct_vlm_repaired'/('direct_'+Q) if sub=='historical' else FAIR/sub/'adapted'
        yield 'shape',model,direct,False
        yield 'image',model,direct,False
        yield 'hybrid',model,FAIR/'hybrid'/sub/'retained',False
    yield 'shape','R8 pre-partition',R8/'pre',False
    for front in FRONTS:
        if front=='GT':
            for name,root in zip(list(controls.values())[:3],[B/'common/type_TextMatching',B/'common/type_SAGEE',UP/'common/type_TextSAGEE']):
                yield 'fixed_GT',name,root,False
            for m,k in [(F,'Flash'),(Q,'Qwen')]:
                yield 'fixed_GT',controls[k],ARCHIVE/m/front/'type_FullEvidence',False
        else:
            for sub,task in [('off','fixed'),('native','e2e'),('dict','shared')]:
                for k,label in controls.items():
                    yield task+'_'+front,label,FAIR/'paired'/front/(k+'_'+sub),False
        for m,n in [(F,'DS-Flash'),(Q,'Qwen3.7')]:
            yield 'fixed_'+front,'Before arbitration ('+n+')',UP/'component_ablation'/m/front/('type_QueryOnly' if front=='GT' else 'ablation_acd_off_'+front+'_QueryOnly'),False
        yield 'fixed_'+front,'R8 classifier (fixed)',OUT/'fixed'/front,False
    yield 'edges','Original graph builder',OUT/'fixed_edges',False
    yield 'edges','R8 graph builder',R8/'post',False
    yield 'e2e_R8','R8 full pipeline',R8/'post',False

def strict(preds,refs,min_iou=.5):
    if not len(preds) or not len(refs):return [-1]*len(preds)
    p=np.array(preds,dtype=object);g=np.array(refs,dtype=object)
    i,j=sh.STRtree(g).query(p)
    intersect=sh.area(sh.intersection(p[i],g[j]))
    iou=np.zeros((len(p),len(g)))
    iou[i,j]=intersect/(sh.area(p[i])+sh.area(g[j])-intersect)
    return np.where(iou.max(1)>min_iou,iou.argmax(1),-1).tolist()

def job(item):
    idx,(task,name,folder,raw)=item
    threshold=.7 if task=='shape' else .5
    files=[folder/(n+('_raw.jsonld' if raw else '.jsonld')) for n in names()]
    assert len(files)==140 and all(p.is_file() for p in files),folder
    files_hash={p.name:sha(p) for p in files}
    args=({'name':name,'dir':str(folder)},'output/v3/gt',KEYS)
    old=bm.match_to_gt
    try:
        bm.match_to_gt=strict
        scores={}
        if task=='shape':scores['contour']=ev.evaluate_contour(*args,threshold,raw=raw)
        if task not in ('shape','edges'):scores['function']=ev.evaluate_type(*args,L,threshold)
        if task=='edges' or task.startswith('e2e') or task in ('image','hybrid'):scores['graph']=ev.evaluate_topology(*args,threshold)
    finally:bm.match_to_gt=old
    for k,v in scores.items():
        assert v['n_drawings']==140 and set(v['per_drawing'])==set(KEYS),(task,name,k)
        a=v['aggregate']
        if k=='graph':assert a['tp']+a['fn']==5992
        else:assert a['n_gt']==6383
    row=dict(task=task,method=name,folder=folder.as_posix(),raw=raw,threshold=threshold,comparison='>',sha256=files_hash,scores=scores)
    dest=OUT/'scores'/f'{idx:02d}.json.gz'
    with gzip.open(dest,'wt',encoding='utf8',compresslevel=4) as f:json.dump(row,f,ensure_ascii=False,allow_nan=False)
    print(idx,task,name,flush=True)
def main():
    assert (OUT/'controls.json').exists()
    assert strict([sh.box(0,0,1,1)],[sh.box(0,0,2,1)],.5)==[-1]
    assert strict([sh.box(0,0,7,1)],[sh.box(0,0,10,1)],.7)==[-1]
    assert strict([sh.box(0,0,8,1)],[sh.box(0,0,10,1)],.7)==[0]
    assert strict([sh.box(0,0,1,1)],[sh.box(-5,-5,5,5)],.5)==[-1]
    (OUT/'scores').mkdir(exist_ok=True)
    todo=list(enumerate(jobs()))
    todo=[x for x in todo if not (OUT/'scores'/f'{x[0]:02d}.json.gz').exists()]
    with ProcessPoolExecutor(4) as pool:list(pool.map(job,todo))
if __name__=='__main__':main()
