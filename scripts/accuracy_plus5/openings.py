"""Door geometry inferred from native CAD, without labels or reference graphs."""
from r06 import *
from shapely.geometry import LineString

def swings(d):
    # Test both possible positions of the open leaf using the radial
    # strokes and support at the opposite jamb.
    op=[LineString(a) for k,a,z in d['parts'] if k=='opening' and not z]
    wall=[LineString(a) for k,a,z in d['parts'] if k=='wall']
    ot=sh.STRtree(op);wt=sh.STRtree(wall)
    found=[]
    for k,x,curved in d['parts']:
        if k!='opening' or not curved or len(x)<6:continue
        a,b,c=x[0],x[len(x)//2],x[-1]
        try:o=np.linalg.solve(2*np.array([a-b,c-b]),[a@a-b@b,c@c-b@b])
        except np.linalg.LinAlgError:continue
        r=np.linalg.norm(a-o)
        if not 380<r<1670 or np.max(abs(np.linalg.norm(x-o,axis=1)-r))>18:continue
        if not .8<np.linalg.norm(a-c)/r<1.8:continue
        def leafscore(v):
            segment=LineString([o,v])
            zone=segment.buffer(58,cap_style='flat')
            ids=ot.query(zone,predicate='intersects')
            support=max((op[j].intersection(zone).length for j in ids),default=0.)
            jamb=0. if not wall else max(0,1-wall[wt.nearest(Point(v))].distance(Point(v))/300)
            return support/r-.75*jamb
        u,v=(a,c) if leafscore(a)>leafscore(c) else (c,a)
        e=(v-o)/r
        # Direction normal to the threshold pointing into the swing.
        normal=np.array([-e[1],e[0]])
        if normal@(u-o)<0:normal=-normal
        mid=(o+v)*.5
        if any(np.linalg.norm(mid-m)<90 for m,_,_,_ in found):continue
        found.append((mid,e,normal,r))
    return found

def support(d):
    return tuple(sh.STRtree([LineString(a) for k,a,r in d['parts'] if k==cat]) for cat in ['wall','opening'])

def strength(tree,poly,r=95):
    near=poly.buffer(r)
    ids=tree.query(near,predicate='intersects')
    return sh.length(sh.intersection(tree.geometries[ids],near)).sum()/poly.length if len(ids) else 0.

def group(t):
    if t in ['PublicCorridor','MainCorridor','SecondaryCorridor']:return 'Corridor'
    if t in ['VentilationRoom','WaterRoom','ElectricalRoom']:return 'EquipmentRoom'
    if t=='SunRoom':return 'Balcony'
    return t

def prune(pool,d):
    wt,ot=support(d)
    ann=normalized(d)
    kept=[]
    for p in pool:
        if p.area<2.6e6 and not any(p.contains(c) for _,c in ann):
            wall=strength(wt,p)
            if wall<.77 and strength(ot,p)>.49:continue
        kept.append(p)
    return kept

class Context(Evidence):
    def __init__(self,d):
        super().__init__(d)
        self.wt,self.ot=support(d)
    def label(self,p,tags):
        v=super().label(p,tags)
        if tags or v not in ('EquipmentRoom','Corridor','ElevatorShaft'):return v
        if v=='EquipmentRoom' and strength(self.wt,p)<.66:
            for j in self.ref.query(p):
                g,k=self.old[j]
                if g.contains(p.centroid) and g.area>p.area*1.6:return k
            # Propagate nearby room labels through free space only.
            candidates=sorted(((c.distance(p),k,c) for k,c in self.notes if c.distance(p)<1900),key=lambda x:x[0])
            for dist,t,c in candidates:
                ray=LineString([p.representative_point(),c])
                if not len(self.wt.query(ray,predicate='intersects')):return t
            return 'Corridor'
        return v

def links(d,ps,types):
    labels=list(map(group,types))
    portals=swings(d)
    edges=set()
    tree=sh.STRtree(ps)
    def add(a,b):
        if a is not None and b is not None and a!=b:edges.add(tuple(sorted((int(a),int(b)))))
    # Cast strips normal to a closed leaf from both sides of the jamb.
    for m,e,u,r in portals:
        hits=[]
        for side in (-1,1):
            reach=1350 if side==1 else 940
            strip=LineString([m+u*side*65,m+u*side*reach]).buffer(.23*r,cap_style='flat')
            score=[]
            for j in tree.query(strip,predicate='intersects'):
                g=ps[j]
                s=strip.intersection(g).area/strip.area
                if s<.035:continue
                s+=.31*max(0.,1-g.distance(Point(m))/680)
                if labels[j]=='EquipmentRoom' and r>=730:s*=.56
                score.append((s,int(j)))
            hits.append(max(score)[1] if score else None)
        add(*hits)
    # Use detected door rectangles for openings without a swing symbol.
    for door in d['doors']:
        q=door.centroid
        if any(q.distance(Point(m))<800 for m,_,_,_ in portals):continue
        dist=[]
        for j in tree.query(door,predicate='dwithin',distance=385):
            overlap=door.buffer(215).intersection(ps[j]).area
            dist.append((q.distance(ps[j])-.0002*overlap,int(j)))
        if len(dist)>=2:
            ab=sorted(dist)[:2]
            add(ab[0][1],ab[1][1])
    # Open-plan subdivisions and close facing rooms with an open route.
    wall,op=support(d)
    a,b=tree.query(ps,predicate='dwithin',distance=385)
    for i,j in zip(a,b):
        if i>=j:continue
        p,q=ps[i],ps[j]
        l,t=labels[i],labels[j]
        gap=p.distance(q)
        if gap<2 and p.buffer(3).intersection(q.boundary).length>270:
            add(i,j);continue
        pair={l,t}
        hall='Corridor' in pair
        outdoor='Balcony' in pair or 'Garden' in pair
        connected=pair<={'LivingRoom','DiningRoom','Kitchen','Corridor','Garden'}
        shaft=hall and bool(pair & {'Stairwell','ElevatorShaft','EquipmentRoom'})
        if not (outdoor or hall or connected):continue
        contact=p.buffer(gap+65).intersection(q.boundary)
        if contact.length<440:continue
        if shaft and gap<=320:
            add(i,j);continue
        if (outdoor and bool(pair & {'LivingRoom','Bedroom','Kitchen','DiningRoom'})) or connected or hall:
            zone=contact.buffer(gap+100)
            blocks=wall.query(zone,predicate='intersects')
            windows=op.query(zone,predicate='intersects')
            thick=sh.length(sh.intersection(wall.geometries[blocks],zone)).sum()/contact.length
            if gap<120 and thick<.68:add(i,j)
            elif outdoor and len(windows) and gap<340 and not hall:add(i,j)
            elif connected and thick<1.48 and gap<=310:add(i,j)
    return edges
