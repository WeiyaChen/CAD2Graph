"""Confirm v3 sources, paired traces and retention of undirected edges between unchanged parents."""
from pathlib import Path
import json,csv,sys,collections
from pairs import read,save,digest,BASE,B,M,CONTS,GT,L,spaces,edges
from vlm import MODELS,INPUT
from score import table,KEYS
def adjacency(p):
    g=read(p)
    a=edges(g)
    nodes=set(a)
    arcs={(i,j) for i,refs in a.items() for j in refs if j in nodes and i!=j}
    return nodes,arcs
def undirected(arcs):return set(tuple(sorted(a)) for a in arcs)
def retention(before,after,tag):
    rows=[]
    for p in sorted(before.glob('*.jsonld')):
        old,src=adjacency(p)
        new,dst=adjacency(after/p.name)
        kept=old&new
        eligible=undirected({(i,j) for i,j in src if i in kept and j in kept})
        out=undirected({(i,j) for i,j in dst if i in kept and j in kept})
        lost=eligible-out
        rows.append(dict(drawing=p.stem,split=len(old-new),original=len(eligible),removed=len(lost),added=len(out-eligible),
                         originally_one_way=sum((i,j) not in src or (j,i) not in src for i,j in lost)))
    assert len(rows)==140
    (BASE/'retention').mkdir(exist_ok=True)
    table(BASE/'retention'/(tag+'.csv'),rows)
    return dict(run=tag,**{k:sum(r[k] for r in rows) for k in list(rows[0])[1:]})
def audit():
    rows=[]
    sources={}
    for c in CONTS:
        d=BASE/'paired'/c
        trace=[read(p) for p in (d/'trace').glob('*.json')]
        assert len(trace)==140 and sorted(t['key'] for t in trace)==KEYS
        for item in trace:
            for rel,expected in item['sources'].items():
                assert expected==digest(Path(rel)),rel
                sources[rel]=expected
            for rel,expected in item['outputs'].items():assert expected==digest(d/rel),rel
            methods=item['methods']
            assert len({m['dict']['geometry_edges_children'] for m in methods.values()})==1
            assert len({m['off']['geometry_edges_children'] for m in methods.values()})==1
        for method in ['Text','Qwen','Flash']:
            rows.append(retention(d/(method+'_off'),d/(method+'_native'),c+'_'+method))
    for m in ['historical']+MODELS:
        d=BASE/'hybrid'/m
        if not (d/'metrics.csv').exists():continue
        rows.append(retention(d/'off',d/'on','direct_'+m))
        for f in (d/'trace').glob('*.json'):
            r=read(f)
            a=Path('input_data/v3/svg')/(f.stem+'.svg')
            p=(B/'direct_vlm_repaired/direct_Qwen3.7-Plus' if m=='historical' else BASE/m/'adapted')/(f.stem+'.jsonld')
            for k,path in [('source',p),('svg',a),('off',d/'off'/p.name),('on',d/'on'/p.name)]:
                assert r[k]==digest(path)
                sources[path.as_posix()]=r[k]
    for f in [*GT.glob('*.jsonld'),L,Path('data/v3/sagee_gtc.cv.json'),Path('data/v3/holdout_gtc/folds.json'),
              *Path('data/v3/holdout_gtc').glob('*.npz'),INPUT/'images.json',*INPUT.glob('input/*.png'),
              Path('src/config/settings_v3.yaml'),*Path('src/enricher').glob('*.py'),*Path('src/spatial/classifiers').glob('*.py'),
              Path('src/vlm/schema.py'),Path('src/vlm/gateway.py'),Path('src/vlm/media.py'),Path('src/io/svg_parser.py'),
              Path('src/io/svg_loader.py'),Path('src/experiment/bench_metrics.py'),Path('src/spatial/sagee/graph.py'),
              Path('src/spatial/sagee/labels.py'),Path('scripts/run_text_sagee_benchmark.py'),Path('scripts/evaluate_benchmark.py'),
              B/'text_sagee/scores.json',B/'common/scores.json',B/'direct_vlm_repaired/scores.json',
              *(B/'anchored_evidence_20261214').glob('*/*/scores.json')]:
        sources[f.as_posix()]=digest(f)
    for row in rows:print(row)
    if '--partial' not in sys.argv:
        assert len(rows)==9
        table(BASE/'retention.csv',rows)
        save(BASE/'sources.json',sources)
if __name__=='__main__':audit()
