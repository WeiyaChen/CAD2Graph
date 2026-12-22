"""Prediction-side input preparation for the end-to-end development study.
No annotated plans or annotated contours are loaded here."""
from prepare import data,read,save,sha,names,B,F,R,ARCHIVE,frozen,load_svg,parse_svg_texts,DictionaryTextLabelNormalizer
from src.io.svg_parser import _parse_coords,_transform_points
from src.experiment.bench_metrics import load_system_spaces
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import re,collections,json,pickle
import shapely as sh,numpy as np
from shapely.geometry import Polygon,Point
ROOT=B/'accuracy70_20261221'
def filename(n):return ROOT/'prepared'/(n+'.pkl')
def load(n):return pickle.loads(filename(n).read_bytes())
def wkt(row):
    w=row.get('geo:asWKT')
    return sh.from_wkt(w if isinstance(w,str) else w['@value'])
def tag(key):
    key=key.upper().split('$')[-1].strip()
    if re.search('标注|面积|填充|HATCH|TEXT|DIMS?|AREA|NAME|ROOM|ANNOT|房间|轴线|图框|DIMENSION|车位',key):return
    for k,rex in [('wall','WALL|WLL|墙|COLUMN|COLU|柱|剪力|结构|^WAL$'),('opening','DOOR|WIN|门|窗|百叶|玻璃|GLASS|^MCB$'),('rail','BALCONY|栏杆|LANGAN|RAIL|扶手|阳台|BACLONY|栏板'),('stairs','楼梯|STAIR|LIFT|电梯|ELEVATOR'),('sight','看线|LINE.SE(E|N)|轮廓|^LINE$')]:
        if re.search(rex,key):return k
def prep(n):
    if filename(n).exists():return
    d=data(n)
    svg=Path('input_data/v3/svg')/(n+'.svg')
    norm=ARCHIVE/F/'normalization'/(n+'.json')
    a=read(norm)
    assert a['svg_sha256']==sha(svg)
    areas=collections.Counter()
    t,pr=load_svg(str(svg))
    scale=float(t.getroot().get('scale'))
    raw=[(x['text'],tuple(x['coords'])) for x in parse_svg_texts(t) if x.get('coords') is not None]
    mapping=DictionaryTextLabelNormalizer().normalize([s for s,_ in raw])
    if a['response']:
        mapping.update(json.loads(a['response']['choices'][0]['message']['content']))
    notes=[(mapping.get(s,'Unknown'),p,s) for s,p in raw]
    parts=[]
    for e in pr:
        ident=e.getparent().get('id') or ''
        areas[ident]+=1
        cat=tag(ident)
        if not cat:continue
        pts=_transform_points(_parse_coords(e,e.tag.split('}')[-1]),scale)
        if pts is None or len(pts)<2 or not np.isfinite(pts).all():continue
        parts.append((cat,np.array(pts),len(pts)>4))
    files=[svg,norm,frozen(F)/(n+'.jsonld'),B/'common/contour_VecFloorSeg'/(n+'_raw.jsonld'),
        R/'trial_02/initial'/(n+'.jsonld'),R/'trial_02/final'/(n+'.jsonld')]
    for p in files:d['hashes'][str(p)]=sha(p)
    elems=[]
    for row in read(files[2])['@graph']:
        if 'bot:Element' in row.get('@type',[]) and row.get('geo:asWKT'):
            elems.append((row.get('rdfs:label',''),wkt(row)))
    d['old']=load_system_spaces(str(files[2]))
    d['vec']=[g for g,_ in load_system_spaces(str(files[3]))]
    for k,f in zip(['pre','post'],files[-2:]):
        d[k]=[g for g,_ in load_system_spaces(str(f))]
    assert all(g.equals_exact(q,1e-5) for g,(q,_) in zip(d['post'],d['old']))
    d.update(parts=parts,notes=notes,elems=elems,layers=areas)
    filename(n).write_bytes(pickle.dumps(d,protocol=5))
if __name__=='__main__':
    (ROOT/'prepared').mkdir(parents=True,exist_ok=True)
    with ProcessPoolExecutor(6) as ex:
        for i,_ in enumerate(ex.map(prep,names()),1):
            if i%35==0:print(i,flush=True)
    assert len(names())==140
    hashes={}
    for n in names():hashes.update(load(n)['hashes'])
    save(ROOT/'sources.json',hashes)
