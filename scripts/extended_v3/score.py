"""Score only complete 140-drawing sets. Run from CAD2Graph."""
import sys,os,json,hashlib,platform,datetime
from collections import Counter
from pathlib import Path
import numpy as np,shapely
from scripts import evaluate_benchmark as evaluator
from src.spatial.sagee.labels import LabelSpace
from extract import convert,BASE,LABELS,DFP
def digest(path):
    with open(path,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def save(path,d):
    path.write_text(json.dumps(d,ensure_ascii=False,allow_nan=False,indent=2),'utf8')
def score(method):
    dest=BASE/(method+'_graphs')
    dest.mkdir(exist_ok=True)
    rows=json.loads((BASE/'images.json').read_text('utf8'))
    keys=[r['key'] for r in rows]
    assert len(keys)==len(set(keys))==140
    gt=Path('output/v3/gt')
    labels=Path('data/v3/cad2graph_sagee_gtc.labels.json')
    space=LabelSpace.load(str(labels))
    assert space.n_class==14
    diagnostics={}
    raw_labels=Counter()
    files={}
    sources=[Path(__file__),Path(__file__).with_name('extract.py'),BASE/'images.json',labels,
             Path('scripts/evaluate_benchmark.py'),Path('src/experiment/bench_metrics.py'),Path('src/vlm/media.py'),
             Path('src/spatial/sagee/labels.py'),Path('src/spatial/sagee/graph.py')]
    for row in rows:
        graph,diag,source=convert(method,row)
        key=row['key']
        diagnostics[key]=diag
        raw_labels.update(diag['labels'])
        path=dest/(row['name']+'.jsonld')
        save(path,graph)
        assert evaluator.bm.drawing_key(str(path))==key
        sources.extend([source,path,Path(evaluator._gt_path(str(gt),key,{}))])
    run={'dir':str(dest),'name':method}
    scores={'contour':evaluator.evaluate_contour(run,str(gt),keys,0.3,raw=False),
            'function':evaluator.evaluate_type(run,str(gt),keys,space,0.3)}
    n_edges=sum(sum(len(node['bot:adjacentZone']) for node in json.loads(path.read_text('utf8'))['@graph']) for path in dest.glob('*.jsonld'))//2
    if method!='dfp' and n_edges:
        scores['adjacency']=evaluator.evaluate_topology(run,str(gt),keys,0.3)
        a=scores['adjacency']['aggregate']
        assert a['tp']+a['fn']==5992
    for s in scores.values(): assert s['n_drawings']==140 and sorted(s['per_drawing'])==sorted(keys)
    c=scores['contour']['aggregate']
    t=scores['function']['aggregate']
    assert c['n_gt']==t['n_gt']==6383
    assert scores['function']['n_covered_gt']==c['n_covered_gt']
    assert sum(d['valid'] for d in diagnostics.values())==c['n_sys']
    assert len(list(dest.glob('*.jsonld')))==140
    total_correct=int(np.trace(np.array(scores['function']['confusion_matrix'])))
    summary=dict(method=method,nonempty=sum(d['valid']>0 for d in diagnostics.values()),output_edges=n_edges,
                 labels=raw_labels,correct=total_correct,**c,accuracy=t['accuracy'],macro_f1=t['macro_f1'],
                 adjacency=scores.get('adjacency',{}).get('aggregate'))
    manifest=dict(created=datetime.datetime.now(datetime.timezone.utc).isoformat(),python=platform.python_version(),
        numpy=np.__version__,shapely=shapely.__version__,iou=0.3,dfp_labels=DFP,mapping=LABELS,
        css=False,hashes={str(p):digest(p) for p in sources})
    save(BASE/(method+'_scores.json'),dict(summary=summary,diagnostics=diagnostics,**scores))
    save(BASE/(method+'_manifest_local.json'),manifest)
    print(json.dumps(summary,ensure_ascii=False,indent=2))
if __name__=='__main__':
    for m in sys.argv[1:]: score(m)
