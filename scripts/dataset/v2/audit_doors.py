"""Fast, read-only ENTITIES inspection of GT door annotations from ASCII DXF."""
from pathlib import Path
import sys as _layout_sys
_layout_sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from scripts.dataset.layout import DATA_ROOT, PROJECT_ROOT, WORKSPACE_ROOT, resolve_source
from collections import Counter
import csv,json,math
from shapely.geometry import MultiPoint

ROOT = DATA_ROOT / "cad_dataset_v2"

def records(p):
    with p.open('r',encoding='utf-8',errors='strict') as f:
        record=[];section=''
        while True:
            code=f.readline()
            if not code:break
            value=f.readline().rstrip('\r\n')
            code=int(code.strip())
            if code==0:
                if record:
                    if record[0]==(0,'SECTION'):
                        section=next((v for c,v in record if c==2),'')
                    elif record[0]==(0,'ENDSEC'):section=''
                    elif section=='ENTITIES':yield record
                record=[(code,value)]
            else:record.append((code,value))

def inspect(p):
    rows=[]
    for tags in records(p):
        attr={c:v for c,v in tags}
        layer=attr.get(8,'')
        if layer.upper() not in {'GT_DOOR','GT_门'}:continue
        typ=tags[0][1]
        # VERTEX/SEQEND belong to POLYLINE; they are not additional doors.
        if typ in {'VERTEX','SEQEND'}:continue
        if attr.get(67,'0').strip()=='1':continue
        points=[]
        if typ=='LWPOLYLINE':
            x=None
            for c,v in tags:
                if c==10:x=float(v)
                elif c==20 and x is not None:points.append((x,float(v)));x=None
        elif typ=='LINE':
            if 10 in attr and 20 in attr and 11 in attr and 21 in attr:
                points=[(float(attr[10]),float(attr[20])),(float(attr[11]),float(attr[21]))]
        if len(points)>=2:
            geom=MultiPoint(points).minimum_rotated_rectangle
            geomtype=geom.geom_type
            maxspan=max(math.dist(a,b) for a in points for b in points)
        else:geomtype='unsupported_or_insufficient_vertices';maxspan=0
        rows.append({'drawing_id':p.stem.removesuffix('_annotated'),'handle':attr.get(5,''),
            'layer':layer,'entity_type':typ,'vertices':len(points),'max_span_drawing_units':maxspan,
            'minimum_rectangle_type':geomtype,
            'current_gt_builder_can_compute_nonzero_rectangle_width':geomtype=='Polygon' and maxspan>0})
    return rows

if __name__=='__main__':
    rows=[]
    for i,p in enumerate(sorted((ROOT/'converted').glob('*.dxf')),1):
        rows+=inspect(p)
        if i%35==0:print(f'Door audit {i}/140',flush=True)
    problems=[r for r in rows if not r['current_gt_builder_can_compute_nonzero_rectangle_width']]
    summary={'door_entities':len(rows),'entity_types':dict(Counter(r['entity_type'] for r in rows)),
        'rectangle_types':dict(Counter(r['minimum_rectangle_type'] for r in rows)),
        'width_compatibility_review_count':len(problems),'affected_drawings':len({r['drawing_id'] for r in problems}),
        'scope':'Model-space GT_DOOR / GT_门 in converted ASCII DXF; LWPOLYLINE and LINE inspected, POLYLINE flagged unsupported by current builder. VERTEX/SEQEND are not counted as extra doors. Checks geometry/width compatibility, not door-room topology or annotation correctness.'}
    (ROOT/'reports/door_audit.json').write_text(json.dumps({'summary':summary,'issues':problems},ensure_ascii=False,indent=2),encoding='utf-8')
    with (ROOT/'reports/door_issues.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]) if rows else ['drawing_id']);w.writeheader();w.writerows(problems)
    print(json.dumps(summary,ensure_ascii=True),flush=True)
