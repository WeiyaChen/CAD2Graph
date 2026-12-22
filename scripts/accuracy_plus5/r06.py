"""Infer residual rooms from orphan CAD text with directional sectional rays and clipped boundaries."""
from r05 import *
def segments(d):
    out=[p for k,p,curved in d['parts'] if k in ('wall','rail','opening','sight') and not (k=='opening' and curved)]
    out += [np.array(w.coords)[:,:2] for w in d['walls']]
    if not out:return np.empty((0,2,2))
    a=np.vstack([np.stack((x[1:],x[:-1]),axis=1) for x in out])
    return a[np.linalg.norm(a[:,1]-a[:,0],axis=1)>180]

def span_guess(k):
    return {'Balcony':(1400,3300),'Garden':(1300,3000),'Bedroom':(3000,3600),
           'Kitchen':(1800,2900),'Bathroom':(1700,2200),'LivingRoom':(3700,4400),
           'DiningRoom':(2600,3200),'Corridor':(1200,3100),'PublicCorridor':(1700,3900),
           'StorageRoom':(750,1700),'EquipmentRoom':(700,1200),'VentilationRoom':(700,1100)}.get(k,(2000,2700))

def estimate(q,k,segs):
    xy=np.array([q.x,q.y])
    near=segs-xy
    near=near[np.all((near.min(1)<6000)&(near.max(1)>-6000),axis=1)]
    if not len(near):return
    a,b=span_guess(k)
    dist=np.full((2,2),np.nan)
    for axis in (0,1):
        perp=1-axis
        lo,hi=near[:,:,perp].min(1),near[:,:,perp].max(1)
        vals=[[],[]]
        for dy in [0,-.16*a,.16*a,-.26*a,.26*a]:
            s=near[(lo<=dy)&(hi>dy)]
            if not len(s):continue
            fac=(dy-s[:,0,perp])/(s[:,1,perp]-s[:,0,perp])
            xs=s[:,0,axis]+fac*(s[:,1,axis]-s[:,0,axis])
            for j,sign in enumerate((-1,1)):
                v=xs*sign
                v=v[(v>max(120,a*.125))&(v<b*1.12)]
                if len(v):vals[j].append(v.min())
        for j,v in enumerate(vals):
            if len(v)>=2:dist[axis,j]=np.median(v)
    support=np.isfinite(dist).sum()
    if support<2:return
    # Use the nearest measured opposed span to orient the fallback dimension.
    span=np.nansum(dist,axis=1)/np.maximum(1,np.isfinite(dist).sum(1))*2
    if span.min()==0:short=np.argmin(abs(span-a)+(span==0)*abs(span.max()-b))
    else:short=span.argmin()
    for i,w in enumerate((a,b) if short==0 else (b,a)):
        pair=dist[i]
        if np.isnan(pair).all():pair[:]=w/2
        elif np.isnan(pair).any():pair[np.isnan(pair)]=max(.26*w,w-np.nansum(pair))
        if pair.sum()>w*1.85:pair[:]=np.minimum(pair,.73*w)
    return sh.box(*(xy-dist[:,0]),*(xy+dist[:,1])),int(support)

def complete(d,pool):
    ann=normalized(d)
    segs=segments(d)
    if not len(segs):return pool
    lo=segs.min((0,1))-2700
    hi=segs.max((0,1))+2700
    new=[]
    for k,q in ann:
        if not (lo[0]<q.x<hi[0] and lo[1]<q.y<hi[1]):continue
        if pool and sh.distance(pool,q).min()<115:continue
        got=estimate(q,k,segs)
        if got:new.append((*got,q))
    out=list(pool)
    for p,count,q in sorted(new,key=lambda x:(-x[1],x[0].area)):
        js=np.flatnonzero(sh.intersects(out,p))
        if len(js):
            cut=p.difference(sh.union_all([out[j] for j in js]))
            g=next((a for a in sh.get_parts(cut) if a.contains(q)),None)
            if g is None or g.area<.24*p.area:continue
            p=g
        if p.geom_type=='Polygon' and p.area>2.2e5 and not p.buffer(-140).is_empty:
            out.append(p)
    return out
def predict(d):
    return label_all(complete(d,recover(d)),d,cls=Evidence,notes=normalized)
