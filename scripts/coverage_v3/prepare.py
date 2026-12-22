"""Cache prediction-side geometry only. Run from CAD2Graph, not from this directory."""
from pathlib import Path
import json,hashlib,contextlib,io,pickle,os
from concurrent.futures import ProcessPoolExecutor
import shapely as sh
from shapely.geometry import Polygon,Point,LineString
from src.io.svg_loader import load_svg
from src.io.svg_parser import parse_svg,parse_svg_texts
from src.topology.components import process_compound_instances
from src.spatial.primitives import clean_lines
from src.config.labels import get_wall,get_window,get_door
from src.spatial.classifiers.normalizers import DictionaryTextLabelNormalizer
from src.experiment.bench_metrics import drawing_key,load_system_spaces
B=Path('output/v3/bench')
R=B/'coverage_20261221'
F='DeepSeek-V4-Flash-0731'
Q='Qwen3.7-Plus'
ARCHIVE=B/'anchored_evidence_20261214'
def frozen(model):return ARCHIVE/model/'CDT/e2e_CDT_FullEvidence'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text('utf8'))
def save(p,x):
    p.parent.mkdir(exist_ok=True,parents=True)
    q=p.with_suffix(p.suffix+'.part')
    q.write_text(json.dumps(x,ensure_ascii=False,indent=1,allow_nan=False),'utf8')
    q.replace(p)
def cache(name):return R/'inputs'/(name+'.pkl')
def data(name):return pickle.loads(cache(name).read_bytes())
def names():return sorted(p.name.removesuffix('_modified.svg') for p in Path('output/v3/processed').glob('*_modified.svg'))
def prep(name):
    src=Path('output/v3/processed')/(name+'_modified.svg')
    paths=[src,B/'common/contour_CDT'/(name+'_raw.jsonld'),frozen(F)/(name+'.jsonld'),frozen(Q)/(name+'.jsonld')]
    hashes={str(p):sha(p) for p in paths}
    if cache(name).exists():
        assert data(name)['hashes']==hashes
        return hashes
    with contextlib.redirect_stdout(io.StringIO()):
        tree,pr=load_svg(str(src))
        elements=parse_svg(tree,pr)
        walls=clean_lines([e for e in elements if e['type'] in get_wall()])
        def extract(cat,keys):
            cs=process_compound_instances([e for e in elements if e['type'] in keys],target_category=cat)
            return [Polygon(c.geometry) for c in cs if c.geometry]
        doors=extract('Door',get_door())
        windows=extract('Window',get_window())
        texts=[(t['text'],tuple(map(float,t['coords']))) for t in parse_svg_texts(tree) if t['coords'] is not None]
        labels=DictionaryTextLabelNormalizer().normalize([s for s,_ in texts])
        ann=[(labels[s],pt) for s,pt in texts if labels.get(s)]
        d=dict(name=name,walls=walls,doors=doors,windows=windows,ann=ann,hashes=hashes)
        for k,f in zip(['initial','flash','qwen'],paths[1:]):
            d[k]=[g for g,_ in load_system_spaces(str(f))]
    cache(name).write_bytes(pickle.dumps(d,protocol=5))
    return hashes
if __name__=='__main__':
    (R/'inputs').mkdir(parents=True,exist_ok=True)
    keys=names()
    assert len(keys)==140 and set(drawing_key(n+'.jsonld') for n in keys)==set(read(B/'common/manifest.json')['benchmark_keys'])
    hashes={}
    with ProcessPoolExecutor(6) as ex:
        for i,r in enumerate(ex.map(prep,keys),1):
            hashes.update(r)
            if i%20==0:print(i,flush=True)
    save(R/'source_hashes.json',hashes)
