"""Recover missing geometry from unannotated CAD layers. Prediction only: no GT input."""
import re,cv2
import numpy as np
from prepare import *
from src.io.svg_parser import _transform_points,_parse_coords
from src.spatial.contours.filters import SpaceShapeFilter
from src.enricher.acd_processor import ACDProcessor
cv2.setNumThreads(1)
def lines(d):
    src=Path('input_data/v3/svg')/(d['name']+'.svg')
    t,p=load_svg(str(src))
    scale=float(t.getroot().get('scale'))
    ls=[]
    for e in p:
        key=(e.getparent().get('id') or '').upper().split('$')[-1]
        if re.search(r'标注|面积|填充|HATCH|TEXT|DIMS?|AREA|NAME|ROOM|ANNOT|房间|轴线',key): continue
        if re.search('WALL|WLL1|墙|COLUMN|COLU|柱',key):cat='wall'
        elif re.search('DOOR|WIN|门|窗|百叶|玻璃|GLASS',key):cat='opening'
        elif re.search('BALCONY|栏杆|LANGAN|RAIL|扶手|阳台|BACLONY',key):cat='rail'
        else: continue
        pts=_transform_points(_parse_coords(e,e.tag.split('}')[-1]),scale)
        if pts is None or len(pts)<2 or not np.isfinite(pts).all(): continue
        ls.append((cat,np.array(pts)))
    return ls
def faces(d,close=160,px=20,minimum=2.,erode=250,width=600):
    parts=lines(d)
    if not parts:return []
    pts=np.vstack([a for _,a in parts])
    lo=pts.min(axis=0)-2000
    hi=pts.max(axis=0)+2000
    if max(hi-lo)>110000: # isolate outliers using the dense CAD linework only
        p=np.median(pts,axis=0)
        parts=[(k,a) for k,a in parts if np.abs(a-p).max()<60000]
        if not parts:return []
        pts=np.vstack([a for _,a in parts])
        lo=pts.min(axis=0)-2000; hi=pts.max(axis=0)+2000
    mask=np.zeros(tuple(np.ceil((hi-lo)/px).astype(int)[::-1]),np.uint8)
    for kind,line in parts:
        cv2.polylines(mask,[np.rint((line-lo)/px).astype('int32')],False,255,thickness=1)
    if close:
        size=2*round(close/(px*2))+1
        mask=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((size,size),np.uint8))
    rings,hierarchy=cv2.findContours(255-mask,cv2.RETR_CCOMP,cv2.CHAIN_APPROX_SIMPLE)
    flt=SpaceShapeFilter(min_area_mm2=minimum*1e6,erode_mm=erode,min_width_mm=width)
    out=[]
    def simplify(ring):
        return cv2.approxPolyDP(ring,1.1,True).reshape(-1,2)*px+lo
    for i,r in enumerate(rings):
        if hierarchy[0,i,3]!=-1 or cv2.contourArea(r)*px*px<minimum*1e6:continue
        if cv2.boundingRect(r)[0]==0:continue
        coords=simplify(r)
        if len(coords)<3:continue
        holes=[];j=hierarchy[0,i,2]
        while j>=0:
            hole=simplify(rings[j])
            if len(hole)>=3 and cv2.contourArea(rings[j])*px*px>500000:holes.append(hole)
            j=hierarchy[0,j,0]
        poly=Polygon(coords,holes)
        if not poly.is_valid:poly=poly.buffer(0)
        for g in sh.get_parts(poly):
            if g.geom_type=='Polygon' and not g.is_empty and flt.check(g) is None:out.append(g)
    return out
def split(geo,ann):
    out=[]
    for p in geo:
        notes=[dict(std_label='bldg:'+k,coordinates=pt,raw_text=k) for k,pt in ann if p.contains(Point(pt))]
        tags=list(dict.fromkeys(x['std_label'] for x in notes))
        if len(tags)<2:
            out.append(p)
            continue
        node={'@id':'inst:proposal','@type':['bot:Space',*tags],'geo:asWKT':p.wkt,'props:textAnchors':notes,
              'bot:adjacentZone':[],'bot:containsElement':[]}
        with contextlib.redirect_stdout(io.StringIO()):
            obj=ACDProcessor({'@graph':[node]},verbose=False).process()
        pieces=[sh.from_wkt(row['geo:asWKT']) for row in obj['@graph']]
        if pieces and all(g.is_valid and g.area>0 for g in pieces) and abs(sum(g.area for g in pieces)-p.area)<1:
            out.extend(pieces)
        else:out.append(p)
    return out
def first(d):
    if d['walls']:return d['initial'],d['flash']
    ps=faces(d)
    return ps,split(ps,d['ann'])
