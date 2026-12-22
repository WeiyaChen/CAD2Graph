"""Prediction code. All lengths use the original plan coordinates (mm)."""
from openings import *
import r08
HALL='Corridor'
LIVING='LivingRoom'
DINING='DiningRoom'
OPEN={HALL,LIVING,DINING}
HERE=B/'adjacency_20261221'
def prior(n):
    return [(g,group(t[0])) for g,t in load_system_spaces(str(ROOT/'round_08'/'post'/(n+'.jsonld')))]
def architectural(d,portals):
    # Remove long radial strokes of swinging leaves before sealing openings.
    strokes=[p for k,p,c in d['parts'] if k in ('wall','rail')]
    ops=[p for k,p,c in d['parts'] if k=='opening' and not c]
    reject=set()
    tree=sh.STRtree([LineString(p) for p in ops])
    for m,e,u,r in portals:
        hinge=m-e*r/2
        leaf=LineString([hinge,hinge+u*r])
        for j in tree.query(leaf,predicate='dwithin',distance=85):
            line=tree.geometries[j]
            if line.length<.32*r or line.length>1.58*r:continue
            if line.intersection(leaf.buffer(92)).length>.76*line.length:reject.add(int(j))
        strokes.append(np.array([m-e*(r/2+130),m+e*(r/2+130)]))
    strokes.extend(p for i,p in enumerate(ops) if i not in reject)
    return strokes
def cells(d,portals,span=280):
    lines=architectural(d,portals)
    return [g for g in small_components(lines,span,px=30) if 1.2e6<g.area<134e6 and not g.buffer(-285).is_empty]
def parts(g,min_area=3.e5):
    for p in sh.get_parts(g):
        if p.geom_type=='Polygon' and p.area>min_area and not p.buffer(-160).is_empty:
            yield p
def conflict_free(items):
    # Clip only geometric overlaps, leaving touching edges intact.
    out=[];pp=[]
    for g,t in items:
        if not g.is_valid:g=g.buffer(0)
        idx=np.flatnonzero(sh.intersects(pp,g))
        if len(idx) and any(g.intersection(pp[j]).area>.01 for j in idx):
            g=g.difference(sh.union_all([pp[j] for j in idx]))
        for q in sh.get_parts(g):
            if q.geom_type=='Polygon' and q.area>=2.e5:
                out.append((q,t));pp.append(q)
    return out

def candidate_areas(d,old,portals,span=280):
    allps=np.array([p for p,t in old],dtype=object)
    tree=sh.STRtree(allps)
    labels=[(group(k),c) for k,c in normalized(d)]
    for p in cells(d,portals,span):
        js=tree.query(p,predicate='intersects')
        areas=sh.area(sh.intersection(p,allps[js]))
        keep=[int(j) for j,a in zip(js,areas) if a>.12e6 and old[j][1] in OPEN and a>old[j][0].area*.53]
        if not keep:continue
        hits=[(k,q) for k,q in labels if p.contains(q)]
        if not (any(old[j][1]==HALL for j in keep) or any(k==HALL for k,c in hits)):continue
        if sum(old[j][0].intersection(p).area for j in keep)<p.area*.34:continue
        fixed=[allps[j] for j in js if j not in keep]
        if fixed:p=p.difference(sh.union_all(fixed))
        for g in parts(p,1.2e6):
            use=[j for j in keep if g.intersection(allps[j]).area>.48*allps[j].area]
            if use:yield g,use,[(k,c) for k,c in hits if g.contains(c)]

def rebuild(d,old,portals,partition,span=280):
    added=[];gone=set()
    for g,idx,notes in candidate_areas(d,old,portals,span):
        if any(j in gone for j in idx):continue
        proposal=partition(g,[old[j] for j in idx],notes)
        if not proposal:continue
        if not any(t==HALL for _,t in proposal):continue
        if sum(q.area for q,t in proposal)<.73*g.area:continue
        gone.update(idx)
        added.extend(proposal)
    return conflict_free([v for j,v in enumerate(old) if j not in gone]+added)
