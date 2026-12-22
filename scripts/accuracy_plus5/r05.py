"""Restore long directional seals. Add independent narrow cavities at finer scale. Carry close text and core evidence into ambiguous rooms."""
from extra import *
def small_components(lines,span=1060,px=30,axis=False,fused=None):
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
        if h[0,i,3]!=-1 or cv2.contourArea(r)*px*px<210000 or cv2.boundingRect(r)[0]==0:continue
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
            if p.geom_type=='Polygon' and p.area>210000 and not p.buffer(-140).is_empty:result.append(p)
    return result

def initial(d):
    a=components(material(d,'straight'),1120,axis=True)
    a=fuse(a,components(material(d),360),.28)
    return fuse(a,d['pre'],.35)
def gaps(pool,extras,ann):
    out=list(pool)
    for p in extras:
        if p.area>1.2e8:continue
        hits=np.flatnonzero(sh.intersects(out,p))
        if len(hits):
            oc=sh.union_all([out[i] for i in hits])
            if p.intersection(oc).area>.3*p.area:continue
            p=p.difference(oc)
        for g in sh.get_parts(p):
            if g.geom_type!='Polygon' or g.area<210000 or g.buffer(-145).is_empty:continue
            marked=any(g.contains(q) for _,q in ann)
            if not marked and g.area<1.7e6:
                if g.area/g.envelope.area<.77 or g.buffer(-185).is_empty:continue
            if marked or g.area<1.7e6 or valid(g):out.append(g)
    return out
def recover(d):
    pool=initial(d)
    ann=normalized(d)
    pool=gaps(pool,small_components(material(d,'straight'),180,px=25),ann)
    return pool
class Evidence(Classify):
    def __init__(self,d):
        super().__init__(d)
        self.notes=normalized(d)
        self.core=[(t,g) for t,g in d['elems'] if t in ('stairs','elevator')]
    def label(self,p,tags):
        if tags:return tags[0][0]
        a=p.area/1e6
        close=[(p.distance(c),k) for k,c in self.notes if p.distance(c)<280]
        if close:return min(close)[1]
        for t,g in self.core:
            if p.intersects(g) and p.intersection(g).area>.28*min(g.area,p.area):
                if t=='stairs':return 'Stairwell'
                if a<8:return 'ElevatorShaft'
        v=super().label(p,[])
        if v=='ElevatorShaft' and a>8:return 'Corridor'
        if v=='EquipmentRoom' and a>=1.6 and p.area/p.envelope.area<.8:return 'Corridor'
        return v
def predict(d):
    return label_all(recover(d),d,cls=Evidence,notes=normalized)
