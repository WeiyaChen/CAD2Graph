"""Supervised variant only. Score possible links from frozen shapes with a drawing-wise out-of-fold forest."""
from r17 import *
import run_adj as ra
from openings import support,strength
from pathlib import Path
from collections import Counter
DST=ra.directory(18)
CUT=.25
CATS=['Balcony','Bathroom','Bedroom','Cloakroom','Corridor','DiningRoom','ElevatorShaft','EquipmentRoom',
      'Garden','Kitchen','LivingRoom','Stairwell','StorageRoom','StudyRoom']
def graph(n,r=17):
    return ra.directory(r)/'post'/(n+'.jsonld')
def predict(d,old):
    return [(p,t[0]) for p,t in load_system_spaces(str(graph(d['case'])))]
def adjacency(d,ps,types):
    row=ra.read(DST/'oof'/(d['case']+'.json'))
    assert row['source']==ra.sha(graph(d['case']))
    return {(int(i),int(j)) for i,j,pr in row['pairs'] if pr>=CUT}
def feature_batch(n):
    # No reference data, drawing ID, absolute position or project identity enters the features.
    d=restricted(n)
    items=predict(dict(case=n),None)
    ps=[p for p,t in items];ts=[group(t) for p,t in items]
    prev=[]
    for r in [15,16,17]:
        ids,rooms,edges=ra.bm.load_space_graph(str(graph(n,r)))
        assert len(ps)==len(rooms) and all(p.equals_exact(q,0) for p,q in zip(ps,rooms))
        near=[set() for p in ps]
        for i,j in edges:near[i].add(j);near[j].add(i)
        prev.append(near)
    ann=normalized(d)
    paths=visible(d,ps)
    door,arc=door_hits(d,ps)
    portals=swings(d)
    def dist(gs):return sh.distance(np.array(ps,dtype=object)[:,None],np.array(gs,dtype=object)[None,:])
    mats=[dist(gs) for gs in ([Point(m) for m,e,v,r in portals],d['doors'],d['windows'])]
    walls,opens=support(d)
    cf=[]
    for r in [8,9,10,12,13]:
        candidates=prior(n) if r==8 else previous(r,{'case':n})
        shapes=np.array([x for x,t in candidates],dtype=object)
        a,b=sh.STRtree(shapes).query(ps)
        pp=np.array(ps,dtype=object)
        vol=sh.area(sh.intersection(pp[a],shapes[b]))
        vals=np.zeros(len(ps))
        np.maximum.at(vals,a,vol/(sh.area(pp[a])+sh.area(shapes[b])-vol))
        cf.append(vals)
    nodes=[]
    for i,p in enumerate(ps):
        t=ts[i];area=p.area*1.e-6
        dims=np.sort(np.diff(np.array(p.bounds).reshape(2,2),axis=0)[0])
        hits=[q for k,q in ann if group(k)==t and p.contains(q)]
        label=[q for k,q in ann if p.contains(q)]
        tagged=min((q.distance(p.centroid) for q in hits),default=9000.)
        buf=p.buffer(-315)
        values=[area,p.length,p.area/p.envelope.area,p.area/p.convex_hull.area,p.area/p.length**2,
                *dims,dims[0]/max(dims[1],.01),buf.area/p.area,len(hits),len(label),tagged,
                len(p.simplify(150).exterior.coords),strength(walls,p),strength(opens,p)]
        values.extend(x[i] for x in cf)
        values.extend([sum(mat[i]<370) for mat in mats])
        values.extend([int(t==k) for k in CATS])
        for near in prev:values.append(len(near[i]))
        types=Counter(ts[z] for z in prev[-1][i])
        values.extend(types[k] for k in CATS)
        nodes.append(values)
    pairs=set()
    for near in prev:
        pairs.update((i,j) for i,nb in enumerate(near) for j in nb if i<j)
    pairs.update(door)
    tree=sh.STRtree(ps)
    for i,j in zip(*tree.query(ps,predicate='dwithin',distance=1510)):
        if i>=j or (ts[i]==ts[j] and ts[i]!=HALL):continue
        if ps[i].distance(ps[j])<=580 or {ts[i],ts[j]}<={HALL,LIVING,DINING,'Kitchen','Bedroom','Bathroom','Garden'}:
            pairs.add((int(i),int(j)))
    rows=[]
    for key in sorted(pairs):
        i,j=sorted(key,key=lambda k:(ts[k],ps[k].area))
        p,q=ps[i],ps[j];gap=p.distance(q)
        dx=np.minimum(p.bounds[2:],q.bounds[2:])-np.maximum(p.bounds[:2],q.bounds[:2])
        face=p.buffer(gap+100).intersection(q.boundary)
        zone=face.buffer(min(600,gap+90))
        feats=[gap,*np.sort(dx),p.centroid.distance(q.centroid),face.length,
               face.length/p.length,face.length/q.length,*paths.get(key,(0,0,0)),door.get(key,0.),key in arc]
        for z in [walls,opens]:
            idx=z.query(zone,predicate='intersects')
            size=sh.length(sh.intersection(z.geometries[idx],zone)).sum()
            feats.extend([len(idx),size,size/max(1.,face.length)])
        for mat in mats:
            dist_sum=mat[i]+mat[j]
            feats.extend([dist_sum.min(initial=1700.),sum(dist_sum<500),sum(dist_sum<210)])
        for near in prev:
            feats.extend([j in near[i],len(near[i]&near[j]),
                          sum(ts[k]==ts[j] for k in near[i]),sum(ts[k]==ts[i] for k in near[j])])
        rows.append(nodes[i]+nodes[j]+feats)
    return n,sorted(pairs),np.asarray(rows,dtype=np.float32)
