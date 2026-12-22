"""Solve whole circulation cells at two closure scales. Preserve private rooms and use orientation cues around entry doors."""
from r10 import *
from shapely.geometry import MultiPoint
import r10
def reinforcement(d,lines,portals):
    out=list(lines)
    for m,e,u,r in portals:
        out.append(np.array([m-e*(r/2+240),m+e*(r/2+240)]))
    for q in d['doors']:
        if q.is_empty or q.area>5.e6:continue
        x,y,u,v=q.bounds
        if u-x<400 and v-y>480:out.append(np.array([[(x+u)*.5,y-135],[(x+u)*.5,v+135]]))
        if v-y<400 and u-x>480:out.append(np.array([[x-135,(y+v)*.5],[u+135,(y+v)*.5]]))
    return out

def multi(d,portals):
    strokes=architectural(d,portals)
    alt=reinforcement(d,strokes,portals)
    pools=[small_components(strokes,280,px=30),small_components(alt,690,px=30,axis=True)]
    for level,z in enumerate(pools):
        for g in z:
            if 1.35e6<g.area<105e6 and not g.buffer(-280).is_empty:yield level,g

def revise(d,old,portals,component_source=multi):
    labels=[(group(k),q) for k,q in normalized(d)]
    ps=np.array([g for g,t in old],dtype=object)
    tree=sh.STRtree(ps)
    prio=[]
    for lev,p in component_source(d,portals):
        js=tree.query(p,predicate='intersects')
        ov=sh.area(sh.intersection(ps[js],p))
        anchors=[(k,c) for k,c in labels if p.contains(c)]
        keep={int(j) for j,a in zip(js,ov) if old[j][1] in OPEN and a>.43*ps[j].area}
        if not keep:continue
        if sum(a for a,j in zip(ov,js) if j in keep)<p.area*.27:continue
        fixed=[ps[j] for j in js if j not in keep]
        if fixed:p=p.difference(sh.union_all(fixed))
        for g in parts(p,1.25e6):
            notes=[(k,c) for k,c in anchors if g.contains(c) and k in OPEN]
            ks=[k for k,c in notes]
            if ks.count(LIVING)>1 or ks.count(DINING)>1:continue
            use={j for j in keep if g.intersection(ps[j]).area>.41*ps[j].area}
            if not use:continue
            if HALL not in ks and not any(old[j][1]==HALL for j in use):
                if not (LIVING in ks and DINING in ks and g.area/g.envelope.area<.85):continue
            prior=[old[j] for j in sorted(use)]
            if any(k not in ks and k!=HALL and s.area>2.4e6 for s,k in prior):continue
            if lev and g.area<5e6 and HALL not in ks:continue
            cost=lev+.29*(ks.count(HALL)>1)+.06*len(ks)
            prio.append((cost,g,notes,use,prior))
    return sorted(prio,key=lambda it:it[0])
def rebuild_multi(d,old,portals,component_source=multi,partitioner=partitioner):
    solve=partitioner(portals)
    added=[];gone=set()
    for cost,g,notes,idx,prior in revise(d,old,portals,component_source):
        if gone&idx:continue
        out=solve(g,prior,notes)
        if not out or not any(t==HALL for p,t in out):continue
        if sum(p.area for p,t in out)<g.area*.73:continue
        added.extend(out)
        gone.update(idx)
    return conflict_free([v for j,v in enumerate(old) if j not in gone]+added)
def predict(d,old):
    return rebuild_multi(d,old,swings(d))
def adjacency(d,ps,types):
    pairs=r10.adjacency(d,ps,types)
    if not ps:return pairs
    tree=sh.STRtree(ps)
    def redundant(i,j):
        pair={types[i],types[j]}
        if pair in ({'Corridor','Corridor'},{'Corridor','EquipmentRoom'}):
            h=i if types[i]==HALL else j
            if ps[h].area<3.6e6:return True
        if pair=={'Corridor','EquipmentRoom'}:
            k=i if types[i]=='EquipmentRoom' else j
            if ps[k].area/ps[k].envelope.area<.78 or ps[k].area>2.5e6:return True
        if pair in ({'Corridor','Bathroom'},{'Corridor','Kitchen'},{'Corridor','Bedroom'}):
            h=i if types[i]==HALL else j
            if ps[h].area<2.25e6:return True
        return False
    edges={k for k in pairs if not redundant(*k)}
    # Private sanitary rooms with only a bedroom or dressing room as their access.
    for i,p in enumerate(ps):
        if types[i] not in ('Cloakroom','Bathroom') or not plausible(p,types[i]):continue
        if any(i in e for e in edges):continue
        choices=[]
        for j in tree.query(p,predicate='dwithin',distance=290):
            if types[j] not in ('Bedroom','Cloakroom','Corridor','Bathroom') or i==j or types[i]==types[j]:continue
            if not plausible(ps[j],types[j]):continue
            q=ps[j]
            s=p.buffer(340).intersection(q.boundary).length
            if s>630:choices.append((s-(p.distance(q)*5),int(j)))
        if choices:
            edges.add(tuple(sorted((i,max(choices)[1]))))
    return edges
