"""Joint rectangular partition with a continuous path serving open-plan doors."""
from r09 import *
import r09
def axis_candidates(poly,q,t,notes,axes):
    ranges=[]
    nmin,nmax,typical=(2150,6200,3900) if t==LIVING else (1350,5200,2750)
    for dim,(c,axis) in enumerate(zip(q.coords[0],axes)):
        coords=list(axis)
        for k,p in notes:
            if k==HALL:
                v=p.coords[0][dim]
                for w in [v-590,v+590]:
                    if min(abs(axis-w),default=0)>215 and axis[0]<w<axis[-1]:coords.append(w)
        for val in axis:
            if abs(val-c)>typical*1.55:continue
            for w in [val-1130,val+1130]:
                if min([abs(x-w) for x in coords],default=0)>260 and axis[0]<w<axis[-1]:coords.append(w)
        ranges.append([(x,y) for x in coords if x<c+75 for y in coords if y>c-75 and nmin<y-x<nmax])
    if not all(ranges):return []
    rects=np.array([(x,y,u,v) for x,u in ranges[0] for y,v in ranges[1]])
    lo=rects[:,:2];hi=rects[:,2:];dims=hi-lo
    size=dims[:,0]*dims[:,1];asp=dims.max(1)/dims.min(1)
    score= -.54*abs(np.log(asp/(1.11 if t==LIVING else 1.28)))-.45*abs(np.log(size/(15.e6 if t==LIVING else 7.75e6)))
    score-=np.linalg.norm(((hi+lo)/2-q.coords[0])/dims,axis=1)*.75
    for kt,pt in notes:
        if pt.equals(q):continue
        margin=np.minimum(np.array(pt.coords[0])-lo,hi-np.array(pt.coords[0])).min(1)
        score-=np.clip((margin+410)/650,0,1)*(2.2 if kt==HALL else 5)
    for l,axis in enumerate(axes):
        for z in (lo[:,l],hi[:,l]):
            score+=np.where(np.min(abs(axis[:,None]-z),0)<145,.235,0)
    ix=np.argsort(-score)[:125];boxes=sh.box(*rects[ix].T)
    fit=sh.area(sh.intersection(poly,boxes))/size[ix]
    zone=poly.boundary.buffer(130)
    wt=sh.length(sh.intersection(sh.boundary(boxes),zone))/sh.length(boxes)
    score=score[ix]-6.4*(1-fit)+1.3*wt
    out=[]
    for j in np.argsort(-score):
        if score[j]<-1.8 or fit[j]<.74:continue
        bounds=rects[ix[j]]
        if any(np.max(abs(bounds-a[2]))<260 for a in out):continue
        out.append((boxes[j],score[j],bounds))
        if len(out)>=14:break
    return out

def choose(poly,active,notes,doors):
    axes=coords(poly)
    lists=[axis_candidates(poly,c,t,notes,axes) for t,c in active]
    if not all(lists):return
    # Cost of blocking straight access through narrow junctions and doorways.
    lo=np.array(poly.bounds[:2]);hi=np.array(poly.bounds[2:])
    step=140.
    xs,ys=np.meshgrid(np.arange(lo[0]+60,hi[0],step),np.arange(lo[1]+60,hi[1],step))
    base=sh.contains_xy(poly,xs,ys)
    if not base.any():return
    rr=[]
    for group_ in lists:
        vals=[]
        for rect,s,r in group_:
            mask=(xs>r[0])&(xs<r[2])&(ys>r[1])&(ys<r[3])&base
            blocks=sum(rect.contains(c) for c in doors)
            vals.append((rect,s-.42*blocks,r,mask))
        rr.append(vals)
    if len(rr)==1:rr.append([(None,0,None,np.zeros_like(base))])
    best=None;rank=-1e6
    for a,s1,u,m1 in rr[0]:
        for b,s2,v,m2 in rr[1]:
            clash=(m1&m2).sum()
            if clash>16:continue
            used=m1|m2
            path=(base&~used).astype('uint8')
            total=path.sum()
            if total<54:continue
            cut=cv2.morphologyEx(path,cv2.MORPH_OPEN,np.ones((5,5),np.uint8),borderType=cv2.BORDER_CONSTANT,borderValue=0)
            num,cc,props,centers=cv2.connectedComponentsWithStats(cut,connectivity=4)
            if num<2:continue
            largest=props[1:,cv2.CC_STAT_AREA].max()
            thin=cv2.erode(cut,np.ones((13,13),np.uint8),borderType=cv2.BORDER_CONSTANT,borderValue=0).sum()
            s=s1+s2-.025*clash-2.6*(1-largest/total)-.006*thin
            if b is not None:
                gap=max(np.r_[u[:2]-v[2:],v[:2]-u[2:]])
                if 700<gap<1670:s+=.52-.0006*abs(gap-1100)
                elif gap>0 and gap<740:s-=.55
            if s>rank:rank=s;best=[a,b]
    return best

def joint(g,prior,notes,doorpoints):
    coarse=r09.rooms(g,prior,notes)
    if any(k not in OPEN for k,c in notes):return coarse
    active=[(k,c) for k,c in notes if k!=HALL]
    if not 1<=len(active)<=2 or len(set(t for t,c in active))<len(active):return coarse
    if not any(k==HALL for k,c in notes) and len(active)==1:return coarse
    if any(not any(k==t for k,c in active) for p,t in prior if t!=HALL and p.area>2.4e6):return coarse
    poly=smooth(g)
    doors=[p for p in doorpoints if poly.contains(p)]
    boxes=choose(poly,active,notes,doors)
    if not boxes:return coarse
    out=[]
    for (t,q),box in zip(active,boxes):
        geom=max(parts(poly.intersection(box),1.55e6),key=lambda x:x.area,default=None)
        if geom is None or geom.distance(q)>190:return coarse
        out.append((geom,t))
        poly=poly.difference(geom)
    for room in parts(poly,1.3e6):
        if not room.buffer(-365).is_empty:out.append((room,HALL))
    if not any(t==HALL for p,t in out):return coarse
    return out

def partitioner(portals):
    doors=[Point(m+u*k) for m,e,u,r in portals for k in (-535,535)]
    return lambda g,prior,notes:joint(g,prior,notes,doors)
def predict(d,old):
    portals=swings(d)
    return rebuild(d,old,portals,partitioner(portals))
def plausible(g,t):
    size={'Corridor':1.45,'LivingRoom':5.5,'DiningRoom':2.2,'Bedroom':3.1,'Kitchen':1.9,'Bathroom':1.85,
          'ElevatorShaft':2.3,'Stairwell':3.2,'Garden':.8}.get(t,.3)
    return g.area>size*1e6
def adjacency(d,ps,types):
    edges=set()
    for i,j in r08.adjacency(d,ps,types):
        a,b=types[i],types[j];p,q=ps[i],ps[j]
        if not plausible(p,a) or not plausible(q,b):continue
        if a==b and a not in (HALL,):continue
        if a==b==HALL and min(p.area,q.area)<3.1e6:continue
        edges.add((i,j))
    return edges
