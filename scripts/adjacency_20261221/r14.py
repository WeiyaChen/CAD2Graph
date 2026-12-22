"""Sample access paths across walls. Preserve open-plan paths and suppress low-evidence passage fragments."""
from r12 import *
import r12
from collections import defaultdict,Counter
def visible(d,ps,step=45):
    # Each horizontal or vertical scanline contributes only for unobstructed spans.
    if not ps:return {}
    bounds=sh.total_bounds(ps)
    lo=bounds[:2]-200
    nx,ny=np.ceil((bounds[2:]-lo+200)/step).astype(int)
    if nx*ny>12500000:return {}
    labels=np.zeros((ny,nx),np.int32);wall=np.zeros_like(labels,np.uint8)
    def pixel(x):return np.rint((x-lo)/step).astype(np.int32)
    for i,p in enumerate(ps):
        cv2.fillPoly(labels,[pixel(np.array(r.coords)) for r in (p.exterior,*p.interiors)],i+1)
    for k,x,_ in d['parts']:
        if k=='wall':cv2.polylines(wall,[pixel(x)],False,1,1)
    # Exclude a narrow rim of each room to ignore thin slivers beyond a jamb.
    labels[cv2.erode(labels.astype(np.float32),np.ones((3,3),np.uint8))!=labels]=0
    labels[wall>0]=0
    counts=defaultdict(lambda:[0,0,0])
    for a,b in [(labels,wall),(labels.T,wall.T)]:
        y,x=np.nonzero((a[:,1:]!=a[:,:-1]))
        left=a[y,x];right=a[y,x+1]
        keep=(left>0)|(right>0)
        y=y[keep];x=x[keep];left=left[keep];right=right[keep]
        cross=((left[:-1]>0)&(right[1:]>0)&(left[:-1]!=right[1:])&(y[:-1]==y[1:])&(x[1:]-x[:-1]<=850/step))
        idx=np.flatnonzero(cross)
        w=np.cumsum(b,axis=1,dtype=np.int32)
        r=y[idx];c=x[idx];z=x[idx+1]
        for i,j,span,blocks in zip(left[idx]-1,right[idx+1]-1,(z-c)*step,w[r,z]-w[r,c]):
            pair=tuple(sorted((int(i),int(j))))
            s=counts[pair]
            s[0]+=step
            if blocks==0:
                s[1]+=step
                if span<465:s[2]+=step
    return counts

def prune_halls(d,ps,ts,base,paths):
    ann=normalized(d)
    tagged=[any(p.contains(c) and group(k)==t for k,c in ann) for p,t in zip(ps,ts)]
    deg=Counter(j for e in base for j in e)
    out=set()
    for i,j in base:
        a,b=ts[i],ts[j];pair={a,b}
        weak=False
        for u,v in ((i,j),(j,i)):
            if ts[u]!=HALL:continue
            if not tagged[u]:
                if deg[u]<=2 or ts[v] in ('Stairwell','Balcony','EquipmentRoom') or ps[u].area<2.8e6:weak=True
            if deg[u]<=2 and ps[u].area<6.0e6:weak=True
            if ts[v]=='Cloakroom' and deg[v]>1:weak=True
        if weak:continue
        all_,clear,short=paths.get((i,j),(0,0,0))
        if pair=={'Bathroom','Bedroom'} and all_>450 and clear<270 and max(deg[i],deg[j])>1:continue
        if 'Balcony' in pair and pair & {'Bedroom',DINING} and all_>600 and clear<660:continue
        if pair=={'Kitchen',HALL} and all_>550 and clear<370:continue
        out.add((i,j))
    return out
def adjacency(d,ps,ts):
    paths=visible(d,ps)
    base=r12.adjacency(d,ps,ts)
    out=prune_halls(d,ps,ts,base,paths)
    tree=sh.STRtree(ps)
    for i,p in enumerate(ps):
        if ts[i]!=DINING or p.area<2.7e6:continue
        for j in tree.query(p,predicate='dwithin',distance=1460):
            if ts[j]!=LIVING or ps[j].area<6.e6:continue
            gap=p.distance(ps[j])
            touch=p.buffer(gap+115).intersection(ps[j].boundary).length
            if touch>1240:out.add(tuple(sorted((i,int(j)))))
    for (i,j),(touch,clear,short) in paths.items():
        if (i,j) in base:continue
        a,b=ts[i],ts[j];pair={a,b}
        if not all(plausible(ps[z],ts[z]) for z in (i,j)):continue
        if pair in ({'Cloakroom','Bedroom'},{'Bedroom','Bathroom'},{'Kitchen',DINING},{'Bathroom','Cloakroom'}):
            if clear>=405 or ('Cloakroom' in pair and touch>=1020):out.add((i,j))
        if pair in ({HALL,'Bedroom'},{HALL,'Bathroom'},{HALL,'StudyRoom'},{HALL,'EquipmentRoom'}):
            h=i if a==HALL else j
            if ps[h].area>4.5e6 and clear>=520:out.add((i,j))
        if 'Balcony' in pair and pair & {LIVING,'Bedroom','Garden'} and short>=1260:out.add((i,j))
    return out
