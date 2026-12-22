"""Deterministic shared VLM adapter. Keep strict-format outputs as a sensitivity check."""
import math,json,sys
from pathlib import Path
from collections import Counter
from vlm import read,save,BASE,INPUT,MODELS,sha,decode,_parse_json_response
from score import summary,score,table,digest
def expand(poly):
    if not isinstance(poly,list) or not poly:return [],'invalid'
    if all(isinstance(x,(int,float)) for x in poly):poly=[poly]
    if not all(isinstance(p,list) and len(p) in (2,4) for p in poly):return [],'invalid'
    if not all(isinstance(x,(float,int)) and math.isfinite(x) for p in poly for x in p):return [],'invalid'
    if all(len(p)==2 for p in poly):return poly,'pairs'
    if len(poly)==1 and len(poly[0])==4:
        a,b,c,d=poly[0]
        if a==c or b==d:return [],'invalid'
        return [[a,b],[c,b],[c,d],[a,d]],'rectangle'
    if all(len(p)==4 for p in poly):
        if len(poly)<3 or not all(p[2:]==q[:2] for p,q in zip(poly,poly[1:]+poly[:1])):return [],'invalid'
        return [p[:2] for p in poly],'closed_segments'
    return [point for p in poly for point in ([p] if len(p)==2 else [p[:2],p[2:]])],'mixed'
def adapt(row,item):
    raw=_parse_json_response(item['raw']) if item['finish']=='stop' else {}
    counts=Counter()
    for s in raw.get('spaces',[]) if isinstance(raw.get('spaces'),list) else []:
        if not isinstance(s,dict):continue
        s['polygon'],kind=expand(s.get('polygon'))
        counts[kind]+=1
    graph,status=decode(row,json.dumps(raw),item['finish'])
    return graph,status,counts
def materialize(model,partial=False):
    path=BASE/model
    protocol=read(path/'protocol.json')
    signature=sha(json.dumps(protocol,sort_keys=True).encode())
    assert protocol['images_sha256']==digest(INPUT/'images.json')
    rows=[]
    counts=Counter()
    for row in read(INPUT/'images.json'):
        stem=Path(row['image']).stem
        src=path/'raw'/(stem+'.json')
        check=path/'checks'/src.name
        if not check.exists() and partial:continue
        item=read(src)
        old=read(check)
        orig=path/'graphs'/(row['name']+'.jsonld')
        assert old['graph_sha256']==digest(orig) and old['response_sha256']==digest(src)
        assert item['image']==row['image_sha256']==digest(INPUT/'input'/row['image']) and item['protocol']==signature
        assert item['returned_model']==model,item['returned_model']
        graph,status,kinds=adapt(row,item)
        counts.update(kinds)
        dest=path/'adapted'/orig.name
        if not partial:save(dest,graph)
        if not (set(kinds)-{'pairs'}):assert graph==read(orig)
        rows.append(dict(key=row['key'],file=row['image'],status=status,finish=item['finish'],strict_count=old['count'],
                        n_sys=len(graph['@graph']),input_tokens=item['usage']['prompt_tokens'],
                        output_tokens=item['usage']['completion_tokens'],attempts=item['attempts'],
                        **{k:kinds[k] for k in ['pairs','rectangle','closed_segments','mixed','invalid']}))
    print(model,len(rows),Counter(r['status'] for r in rows),counts,flush=True)
    if not partial:
        assert len(rows)==140
        table(path/'responses.csv',rows)
    return rows
def main():
    if '--partial' in sys.argv:
        for m in MODELS:materialize(m,True)
        return
    data=read(BASE.parent/'direct_vlm_repaired/scores.json')['direct_task'][MODELS[0]]
    rows=[dict(model=MODELS[0],setting='historical',nonempty=139,**summary(data))]
    for m in MODELS:
        if len(sys.argv)>1 and m not in sys.argv:continue
        path=BASE/m
        diagnostics=materialize(m)
        for folder,condition,field in [('adapted','enhanced','n_sys'),('graphs','strict','strict_count')]:
            z=score(path/folder)
            save(path/(condition+'_scores.json'),z)
            assert z['contour']['aggregate']['n_sys']==sum(r[field] for r in diagnostics)
            r=dict(model=m,setting=condition,nonempty=sum(r[field]>0 for r in diagnostics),**summary(z))
            rows.append(r)
            print(r)
        table(path/'summary.csv',rows[-2:])
    if all((BASE/m/'summary.csv').exists() for m in MODELS):
        import csv
        combo=[rows[0]]
        for m in MODELS:
            with (BASE/m/'summary.csv').open(encoding='utf-8-sig') as f:combo.extend(csv.DictReader(f))
        table(BASE/'direct.csv',combo)
if __name__=='__main__':main()
