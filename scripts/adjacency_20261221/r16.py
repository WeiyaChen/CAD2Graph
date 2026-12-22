"""Resolve competing door sides, local access and uncertain circulation links using opening direction."""
from r15 import *
import r15
def door_hits(d,ps):
    boxes={};swung=set()
    if not ps:return boxes,swung
    points=[]
    for m,e,u,r in swings(d):
        points.append((m,u,r,True))
    for g in d['doors']:
        if g.area>3.e6:continue
        dims=np.diff(np.array(g.bounds).reshape(2,2),axis=0)[0]
        for axis in range(2):
            if dims[axis]>1.6*dims[1-axis]:continue
            points.append((np.array(g.centroid.coords[0]),np.eye(2)[axis],max(620,dims[1-axis]),False))
    tree=sh.STRtree(ps)
    for m,v,r,s in points:
        hits=[]
        for sign in (-1,1):
            line=LineString([m+sign*v*50,m+sign*v*1010])
            band=line.buffer(min(380,r*.25),cap_style='flat')
            score=[(ps[j].intersection(band).area/band.area-.00045*ps[j].distance(Point(m)),int(j)) for j in tree.query(band,predicate='intersects')]
            if not score:break
            hits.append(max(score))
        if len(hits)!=2:continue
        (x,i),(y,j)=hits
        if i==j or min(x,y)<.11 or x+y<.76:continue
        e=tuple(sorted((i,j)))
        boxes[e]=max(boxes.get(e,0),x+y)
        if s:swung.add(e)
    return boxes,swung
def adjacency(d,ps,ts):
    prev=r14.adjacency(d,ps,ts)
    doors,swung=door_hits(d,ps)
    ann=normalized(d)
    tags=[any(group(k)==t and p.contains(q) for k,q in ann) for p,t in zip(ps,ts)]
    deg=Counter(i for e in prev for i in e)
    neigh=[set() for _ in ps]
    for i,j in prev:neigh[i].add(j);neigh[j].add(i)
    def weak(i):
        if ts[i]!=HALL:return False
        p=ps[i]
        shape=p.area/p.envelope.area
        if not tags[i] and (deg[i]<=3 or p.area>14.e6 or shape>.88):return True
        if deg[i]<=2 and p.area<9.5e6:return True
        if deg[i]<=4 and shape>.91 and p.area<5.e6:return True
        return False
    out=set()
    for i,j in prev:
        pair={ts[i],ts[j]}
        if weak(i) or weak(j):continue
        door=(i,j) in doors
        if not door:
            if pair=={'Kitchen','Balcony'} and any(ts[k]==DINING for k in neigh[i]|neigh[j]):continue
            if pair=={'Garden','Balcony'} and ps[i].distance(ps[j])>40:continue
            if pair=={DINING,LIVING}:
                if ps[i].distance(ps[j])>1300:continue
                if ps[i].distance(ps[j])>900 and not (neigh[i]&neigh[j]):continue
            if pair in ({'Bedroom',LIVING},{'Bedroom',DINING},{'EquipmentRoom','Bedroom'}):continue
        out.add((i,j))
    for (i,j),s in doors.items():
        pair={ts[i],ts[j]}
        if not all(plausible(ps[k],ts[k]) for k in (i,j)):continue
        if pair in ({'Bathroom','Bedroom'},{'Bedroom','Cloakroom'},{'Bathroom','Cloakroom'},{'Bedroom',LIVING},{'Bedroom',DINING}):
            if (i,j) in swung or s>1.08:out.add((i,j))
        if HALL in pair and not weak(i) and not weak(j) and (i,j) in swung:out.add((i,j))
    # Restore access to a private bathroom where the largest shared face belongs to a bedroom.
    for i,p in enumerate(ps):
        if ts[i]!='Bathroom' or any(i in e for e in out):continue
        opts=[]
        for j,q in enumerate(ps):
            if ts[j]!='Bedroom' or not tags[j] or not tags[i] or p.distance(q)>315:continue
            face=p.buffer(360).intersection(q.boundary).length
            if face<1350:continue
            e=tuple(sorted((i,j)))
            opts.append((face-4*p.distance(q)+1800*doors.get(e,0.),e))
        if opts and max(opts)[0]>1150:out.add(max(opts)[1])
    return out
