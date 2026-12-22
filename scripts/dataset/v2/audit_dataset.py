"""Inspect converted/legacy DXFs without modifying them; produce reviewable JSON."""
from pathlib import Path
import sys as _layout_sys
_layout_sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from scripts.dataset.layout import DATA_ROOT, PROJECT_ROOT, WORKSPACE_ROOT, resolve_source
from collections import Counter, defaultdict
import concurrent.futures as cf
import hashlib, json, math, sys
import ezdxf
from ezdxf import disassemble, path as ezpath
from shapely.geometry import Polygon
from shapely.validation import explain_validity

ROOT = DATA_ROOT / "cad_dataset_v2"
BASE = WORKSPACE_ROOT
sys.path.insert(0, str(BASE / 'CAD2Graph'))
from src.config.gt_constants import LAYER_SEMANTIC_MAP, DOOR_LAYERS, FUNCTIONAL_ELEMENT_MAP

def write_json(p, data):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf-8')

def is_gt(layer):
    return layer.upper().startswith('GT_')

def all_layouts(doc):
    # Blocks include model/paper space, avoiding double counting layouts.
    yield from doc.blocks

def room_points(e):
    if e.dxftype() == 'LWPOLYLINE':
        return [(p[0], p[1]) for p in e.get_points('xy')]
    if e.dxftype() == 'POLYLINE':
        return [(v.dxf.location.x, v.dxf.location.y) for v in e.vertices]
    return []

def segments_of(doc):
    # Geometry only; annotations/dimensions/hatches/text do not define this signature.
    # Keep absolute coordinates as well as translation-normalized signatures.
    raw = [e for e in doc.modelspace() if not is_gt(e.dxf.layer) and
           e.dxftype() not in {'DIMENSION','ARC_DIMENSION','LEADER','MULTILEADER','HATCH','TEXT','MTEXT','POINT'}]
    segments = []
    types = Counter()
    skipped = Counter()
    for e in disassemble.recursive_decompose(raw):
        if e.dxftype() in {'TEXT','MTEXT','HATCH','POINT','ATTDEF','ATTRIB'}:
            continue
        if is_gt(e.dxf.layer):
            continue
        types[e.dxftype()] += 1
        try:
            p = ezpath.make_path(e)
            vertices = list(p.flattening(distance=2.0, segments=8))
            for a,b in zip(vertices,vertices[1:]):
                if (a-b).magnitude > 1e-8:
                    segments.append((a.x,a.y,b.x,b.y))
        except Exception:
            skipped[e.dxftype()] += 1
    return segments, types, skipped

def signature(segments, translate=True):
    if not segments:
        return None, [], None
    xs=[x for s in segments for x in (s[0],s[2])]
    ys=[y for s in segments for y in (s[1],s[3])]
    xmin,ymin,xmax,ymax=min(xs),min(ys),max(xs),max(ys)
    dx,dy=(xmin,ymin) if translate else (0,0)
    canonical=[]
    for x1,y1,x2,y2 in segments:
        ends=sorted([(round(x1-dx,3),round(y1-dy,3)),(round(x2-dx,3),round(y2-dy,3))])
        canonical.append(tuple(ends[0]+ends[1]))
    canonical.sort()
    digest=hashlib.sha256(json.dumps(canonical,separators=(',',':')).encode()).hexdigest()
    # Set ignores duplicate overlapping strokes, useful for candidate near-duplicate review.
    return digest, canonical, [xmin,ymin,xmax,ymax]

def audit_file(rel):
    p=ROOT/rel
    r={'path':rel}
    try:
        doc=ezdxf.readfile(p)
        msp=doc.modelspace()
        r.update(version=doc.dxfversion,insunits=doc.units,
                 model_entities=len(msp),entity_types=dict(Counter(e.dxftype() for e in msp)),
                 layer_entities=dict(Counter(e.dxf.layer for e in msp)),
                 gt_entities_all_blocks=sum(is_gt(e.dxf.layer) for b in all_layouts(doc) for e in b),
                 gt_entities_modelspace=sum(is_gt(e.dxf.layer) for e in msp))
        gt_layers=Counter(e.dxf.layer for e in msp if is_gt(e.dxf.layer))
        r['unknown_gt_layers']={l:n for l,n in gt_layers.items() if l.upper() not in LAYER_SEMANTIC_MAP and l.upper() not in DOOR_LAYERS and l.upper() not in FUNCTIONAL_ELEMENT_MAP}
        rooms=[]
        for e in msp:
            layer=e.dxf.layer.upper()
            if not is_gt(layer) or layer in DOOR_LAYERS or layer in FUNCTIONAL_ELEMENT_MAP:
                continue
            pts=room_points(e)
            row={'handle':e.dxf.handle,'layer':e.dxf.layer,'type':e.dxftype(),
                 'semantic_current_code':LAYER_SEMANTIC_MAP.get(layer,'Unknown'),
                 'vertices':len(pts),'explicitly_closed':bool(getattr(e,'is_closed',False)) if e.dxftype()=='POLYLINE' else bool(getattr(e,'closed',False))}
            if len(pts)>=3:
                poly=Polygon(pts)
                row.update(valid=poly.is_valid,area_drawing_units2=poly.area,
                           geometry_issue=explain_validity(poly) if not poly.is_valid else '',
                           bbox=list(poly.bounds))
                if not poly.is_valid:
                    fixed=poly.buffer(0)
                    row['buffer0_result']={'type':fixed.geom_type,'empty':fixed.is_empty,'area':fixed.area}
                if e.dxftype()=='LWPOLYLINE':
                    row['has_bulge']=any(abs(pt[4])>1e-12 for pt in e.get_points())
            else:
                row.update(valid=False,geometry_issue='Room is not a polygon with at least three vertices')
            rooms.append(row)
        r['rooms']=rooms
        r['room_count']=len(rooms)
        r['invalid_rooms']=sum(not x['valid'] or x.get('area_drawing_units2',0)<=0 for x in rooms)
        r['open_rooms']=sum(not x['explicitly_closed'] for x in rooms)
        seg,types,skipped=segments_of(doc)
        norm,canonical,bounds=signature(seg)
        absolute,_,_=signature(seg,False)
        r.update(geometry_signature=norm,absolute_geometry_signature=absolute,
                 geometry_bbox=bounds,geometry_segment_count=len(seg),
                 geometry_types=dict(types),geometry_skipped=dict(skipped))
        # Persist the geometry set once, avoiding repeated costly decoding for comparisons.
        cache=ROOT/'reports/geometry_cache'/f'{hashlib.sha256(rel.encode()).hexdigest()}.json'
        write_json(cache,canonical)
        r['geometry_cache']=str(cache.relative_to(ROOT))
        audit=doc.audit()
        r['audit_errors']=[{'code':int(e.code),'message':e.message} for e in audit.errors]
        r['audit_fixes']=[{'code':int(e.code),'message':e.message} for e in audit.fixes]
        r['status']='readable'
    except Exception as e:
        r['status']='failed'; r['error']=repr(e)
    return r

if __name__=='__main__':
    paths=sorted(str(p.relative_to(ROOT)) for folder in ['converted','sources/legacy'] for p in (ROOT/folder).rglob('*.dxf'))
    results=[]
    # Reads are CPU-heavy; use processes, not agents, with all writes confined to reports.
    with cf.ProcessPoolExecutor(max_workers=4) as pool:
        for i,r in enumerate(pool.map(audit_file,paths),1):
            results.append(r)
            if i%20==0 or r['status']=='failed':
                print(f'Audit {i}/{len(paths)}: {r["status"]}',flush=True)
    write_json(ROOT/'reports/dxf_audit.json',results)
    gt=Counter()
    for r in results:
        if r['path'].startswith('converted'):
            gt.update(r.get('unknown_gt_layers',{}))
    print(json.dumps({'files':len(results),'failed':sum(r['status']=='failed' for r in results),'unmapped_gt_layers':dict(gt)},ensure_ascii=True),flush=True)
