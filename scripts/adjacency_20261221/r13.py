"""Recover straight through-passages from wall-constrained swathes around text anchors."""
from r12 import *
import r12
def local_map(lines):
    arrays=[np.rint(a/55).astype(np.int32) for a in lines]
    bounds=np.array([[*p.min(0),*p.max(0)] for p in arrays])
    def sample(c):
        mid=np.rint(np.array(c.coords[0])/55).astype(np.int32)
        lo=mid-250
        keep=np.flatnonzero((bounds[:,:2]<=mid+250).all(1)&(bounds[:,2:]>=lo).all(1))
        if not len(keep):return
        canvas=np.zeros((501,501),np.uint8)
        cv2.polylines(canvas,[arrays[i]-lo for i in keep],False,255)
        canvas=cv2.morphologyEx(canvas,cv2.MORPH_CLOSE,np.ones((5,5),np.uint8))
        return canvas>0,lo
    return sample

def ribbons(sample,c,public):
    data=sample(c)
    if data is None:return
    field,lo=data
    options=[]
    for axis,a in enumerate((field,field.T)):
        # a has rows perpendicular to movement, columns parallel to the corridor.
        for center in range(244,257,2):
            upper=np.max(np.where(a[:center,:],np.arange(center)[:,None],-1),0)+1
            lower=np.min(np.where(a[center:,:],np.arange(center,len(a))[:,None],len(a)),0)
            for width in ([24,30,36] if public else [18,21,24]):
                y=center-width//2;z=y+width
                bad=np.flatnonzero((upper>y+2)|(lower<z-2))
                x1=max(bad[bad<=250],default=-1)+1;x2=min(bad[bad>250],default=501)
                if x1==0 or x2==501 or x2-x1<45 or x1>=250:continue
                aa=upper[x1:x2];bb=lower[x1:x2]
                coverage=np.mean((np.abs(aa-y)<=4).astype(float)+(np.abs(bb-z)<=4).astype(float))
                weight=min(160,x2-x1)*.010+coverage*.75-.024*abs(width-(27 if public else 21))-.035*abs(250-center)
                if coverage<.35:continue
                xy=np.array([[x1,y],[x2-1,z-1]])
                if axis:xy=xy[:,::-1]
                room=sh.box(*((xy+lo)*55.).ravel())
                options.append((weight,room,axis))
    if options:return max(options,key=lambda t:t[0])

def apply_ribbons(d,items):
    ann=normalized(d)
    anchors=[(k,q) for k,q in ann if group(k)==HALL]
    if not anchors:return items
    portals=swings(d)
    lines=architectural(d,portals)
    if not lines:return items
    sample=local_map(lines)
    planned=[]
    for k,q in anchors:
        res=ribbons(sample,q,k=='PublicCorridor')
        if not res:continue
        score,p,axis=res
        if score<1.38 or p.area<3.6e6:continue
        if any(p.contains(pt) and group(t) not in (HALL,) for t,pt in ann):continue
        planned.append((score,p,q))
    out=items
    for score,p,q in sorted(planned,key=lambda x:-x[0]):
        ov=sh.area(sh.intersection([g for g,t in out],p)) if out else np.zeros(0)
        hit=np.flatnonzero(ov>0)
        hall=[i for i in hit if out[i][1]==HALL]
        if any(ov[i]>.72*p.area and out[i][0].area<2*p.area for i in hall):continue
        if any(ov[i]>.6*p.area and out[i][0].area<1.5*p.area for i in hall):continue
        if sum(ov[i] for i in hit if out[i][1] not in OPEN)>.20*p.area:continue
        if any(t in (LIVING,DINING) and ov[i]>.48*g.area and g.area<22.e6 for i,(g,t) in enumerate(out)):continue
        if any(t==HALL and g.area>1.55*p.area and ov[i]>.54*p.area for i,(g,t) in enumerate(out)) and score<1.85:continue
        stable=[];later=[];merge=[p]
        for i,(g,t) in enumerate(out):
            if not ov[i] or t not in OPEN:
                stable.append((g,t));continue
            rem=g.difference(p)
            if t==HALL and ov[i]>g.area*.35 and g.area<p.area*1.20:
                if g.area-ov[i]<p.area*.44:merge.append(g);continue
            for part in parts(rem,1.1e6):
                if part.buffer(-310).is_empty:continue
                later.append((part,t))
        h=sh.union_all(merge)
        if h.geom_type!='Polygon':continue
        out=conflict_free(stable+[(h,HALL)]+later)
    return out
def predict(d,old):return apply_ribbons(d,r12.predict(d,old))
adjacency=r12.adjacency
