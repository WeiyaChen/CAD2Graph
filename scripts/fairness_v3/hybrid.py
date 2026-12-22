"""Secondary control: give the direct predictions the original CAD text for CSS only.
No changes to the image-only results. No CAD2KG classifier, components or GT for inference.
"""
import contextlib,copy,io,sys,math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from src.io.svg_loader import load_svg
from src.io.svg_parser import parse_svg_texts
from src.spatial.classifiers.text_matching import TextMatchingClassifier
from pairs import (B,BASE,read,save,digest,spaces,labels,SharedCSS,SemanticEnricher,
                   GeometryEnricher,TopologyEnricher,anchors,targets,geometry,edges)
from vlm import MODELS,INPUT
from score import score,summary,table
HIST=B/'direct_vlm_repaired'/('direct_'+MODELS[0])
def step(job):
    setting,row=job
    root=BASE/'hybrid'/setting
    filename=row['name']+'.jsonld'
    trace=root/'trace'/(row['name']+'.json')
    if trace.exists():return
    src=(HIST if setting=='historical' else BASE/setting/'adapted')/filename
    svg=Path(row['source'])
    assert digest(svg)==row['source_sha256']
    graph=read(src)
    with contextlib.redirect_stdout(io.StringIO()):
        tree,_=load_svg(str(svg))
        texts=[dict(text=x['text'],point=x['coords']) for x in parse_svg_texts(tree) if x['coords'] is not None]
        blank=copy.deepcopy(graph)
        for node in spaces(blank).values():
            node['@type']=['bot:Space']
        reader=SemanticEnricher(blank,texts)
        preds=TextMatchingClassifier().classify(contours=reader._build_contours(),texts=reader._build_texts())
        reader._apply_predictions(preds)
        mask,coords=targets(blank),anchors(blank)
        pre=copy.deepcopy(graph)
        for sid,node in spaces(pre).items():
            if sid in mask:node['props:textAnchors']=coords[sid]
        assert geometry(pre)==geometry(graph) and edges(pre)==edges(graph)
        for mode in ['off','on']:
            branch=copy.deepcopy(pre)
            g=SharedCSS(branch,mask if mode=='on' else set()).process()
            g=TopologyEnricher(GeometryEnricher(g).enrich()).execute_enrichment()
            if mode=='off':assert geometry(g)==geometry(graph) and edges(g)==edges(graph)
            save(root/mode/filename,g)
        removed=set(spaces(graph))-set(spaces(g))
        assert removed<=mask
        save(trace,dict(key=row['key'],eligible=len(mask),split=len(removed),source=digest(src),svg=digest(svg),
                        off=digest(root/'off'/filename),on=digest(root/'on'/filename)))
def compare(setting):
    root=BASE/'hybrid'/setting
    original=(read(HIST.parent/'scores.json')['direct_task'][MODELS[0]] if setting=='historical'
              else read(BASE/setting/'enhanced_scores.json'))
    records=[read(f) for f in (root/'trace').glob('*.json')]
    assert len(records)==140
    rows=[]
    for m in ['off','on']:
        z=score(root/m)
        if m=='off':
            assert z['type']['confusion_matrix']==original['type']['confusion_matrix']
            assert z['topology']['aggregate']==original['topology']['aggregate']
            actual,expected=summary(z),summary(original)
            for key in actual:
                assert actual[key]==expected[key] or (key=='miou' and math.isclose(actual[key],expected[key],abs_tol=1e-12,rel_tol=0)),key
        save(root/(m+'_scores.json'),z)
        rows.append(dict(setting=setting,css=m,eligible=sum(r['eligible'] for r in records),
                         split=sum(r['split'] for r in records) if m=='on' else 0,**summary(z)))
    table(root/'metrics.csv',rows)
    print(setting,[(r['split'],r['correct'],r['adjacency_f1']) for r in rows],flush=True)
if __name__=='__main__':
    settings=sys.argv[1:] or ['historical']+MODELS
    jobs=[(m,r) for m in settings for r in read(INPUT/'images.json')]
    with ProcessPoolExecutor(max_workers=4) as pool:list(pool.map(step,jobs))
    for m in settings:compare(m)
