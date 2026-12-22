"""Layer-based barrier extraction and conservative candidate fusion, in millimetres."""
from inputs import *
import cv2
cv2.setNumThreads(1)
def material(d,mode='all'):
    items=d['parts']
    return [p for k,p,a in items if k in ['wall','rail','opening'] and not (mode=='straight' and k=='opening' and a)]
def components(lines,span=1060,px=30,axis=False,fused=None):
    if not lines:return []
    v=np.vstack(lines);lo=v.min(0)-2000;hi=v.max(0)+2000
    if max(hi-lo)>95000:
        center=np.median(v,0)
        lines=[p for p in lines if abs(p-center).max()<55000]
        if not lines:return []
        v=np.vstack(lines);lo=v.min(0)-2000;hi=v.max(0)+2000
    mask=np.zeros(tuple(np.ceil((hi-lo)/px).astype(int)[::-1]),np.uint8)
    arr=[np.rint((p-lo)/px).astype('int32') for p in lines]
    cv2.polylines(mask,arr,False,255,thickness=1)
    if span:
        size=2*round(span/(2*px))+1
        if axis:
            hx=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((1,size),np.uint8))
            hy=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((size,1),np.uint8))
            mask=hx|hy
        else:mask=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((size,size),np.uint8))
    if fused:fused(mask,lo,px)
    rings,h=cv2.findContours(255-mask,cv2.RETR_CCOMP,cv2.CHAIN_APPROX_SIMPLE)
    result=[]
    def poly(r):return cv2.approxPolyDP(r,1.2,True).reshape(-1,2)*px+lo
    for i,r in enumerate(rings):
        if h[0,i,3]!=-1 or cv2.contourArea(r)*px*px<300000 or cv2.boundingRect(r)[0]==0:continue
        outer=poly(r)
        if len(outer)<3:continue
        holes=[];j=h[0,i,2]
        while j>=0:
            q=poly(rings[j])
            if len(q)>=3 and cv2.contourArea(rings[j])*px*px>360000:holes.append(q)
            j=h[0,j,0]
        g=Polygon(outer,holes)
        if not g.is_valid:g=g.buffer(0)
        for p in sh.get_parts(g):
            if valid(p):result.append(p)
    return result
def valid(p,area=.65):
    return p.geom_type=='Polygon' and p.area>=area*1e6 and 4*np.pi*p.area>0.08*p.length**2 and p.area/p.convex_hull.area>.24 and not p.buffer(-250).is_empty
def fuse(a,b,limit=.15):
    if not b:return a
    pool=list(a)
    for g in sorted(b,key=lambda p:p.area,reverse=True):
        if not g.is_valid:g=g.buffer(0)
        if not valid(g):continue
        hits=np.flatnonzero(sh.intersects(pool,g))
        if len(hits):
            ov=sh.union_all([pool[i] for i in hits])
            if g.intersection(ov).area>g.area*limit:continue
            g=g.difference(ov)
            if not valid(g):continue
        pool.append(g)
    return pool
def clean(d):
    return [(k,Point(pt)) for k,pt,s in d['notes'] if k not in ['Unknown','Entrance']]
def split_text(poly,anchors):
    if len(anchors)<2:return [(poly,anchors)]
    seeds=[]
    for k,pt in anchors:
        if all(pt.distance(q)>400 and (k!=l or pt.distance(q)>1600) for l,q in seeds):
            seeds.append((k,pt))
    if len(seeds)<=1:return [(poly,seeds)]
    cells=sh.voronoi_polygons(sh.MultiPoint([q for l,q in seeds]),extend_to=poly.envelope,ordered=True)
    out=[]
    for x,seed in zip(cells.geoms,seeds):
        p=x.intersection(poly)
        if p.geom_type!='Polygon':
            p=next((a for a in sh.get_parts(p) if a.contains(seed[1])),None)
        if p is not None and p.area>=4e5:out.append((p,[seed]))
    return out if len(out)>1 and sum(x.area for x,_ in out)>.96*poly.area else [(poly,seeds)]
class Classify:
    def __init__(self,d):
        self.d=d
        self.old=[(p,t[0]) for p,t in d['old'] if t and t[0] not in ['Unknown','Entrance']]
        self.elems=[(t,p.centroid) for t,p in d['elems'] if t in ['elevator','stairs','bed','toilet','gas stove','sofa','bath','bath tub']]
        self.stair=[Point(p.mean(axis=0)) for k,p,a in d['parts'] if k=='stairs']
        self.ref=sh.STRtree([g for g,_ in self.old])
    def label(self,p,tags):
        if tags:return tags[0][0]
        v=[t for t,c in self.elems if p.contains(c)]
        if 'elevator' in v:return 'ElevatorShaft'
        if 'stairs' in v:return 'Stairwell'
        a=p.area/1e6
        step=sum(p.contains(pt) for pt in self.stair)
        if step>=5 and a>=6:return 'Stairwell'
        if step>=1 and 2<a<6:return 'ElevatorShaft'
        best=.35;label=None
        for i in self.ref.query(p):
            q,k=self.old[i]
            inter=q.intersection(p).area
            value=inter/(p.area+q.area-inter)
            if value>best:best=value;label=k
        if label:return label
        for clue,t in [('bed','Bedroom'),('toilet','Bathroom'),('bath','Bathroom'),('bath tub','Bathroom'),('gas stove','Kitchen'),('sofa','LivingRoom')]:
            if clue in v:return t
        if a<2.4:return 'EquipmentRoom'
        if 2.4<=a<5.8 and p.area/p.envelope.area>.9 and p.length**2/p.area<17:return 'ElevatorShaft'
        return 'Corridor'
def label_all(geo,d,cls=Classify,notes=clean,splitter=split_text):
    classify=cls(d);ann=notes(d)
    post=[]
    for p in geo:
        tags=[(t,q) for t,q in ann if p.contains(q)]
        for q,hits in splitter(p,tags):post.append((q,classify.label(q,hits)))
    return geo,post
