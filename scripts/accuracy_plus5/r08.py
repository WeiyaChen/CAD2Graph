"""Isolate lift cars and stairs, restore narrow circulation space and resolve doorway and window ambiguities."""
from openings import *
from shapely.ops import nearest_points

def lift_cars(d):
    diags=[]
    for k,p,_ in d['parts']:
        if k!='stairs' or len(p)!=2:continue
        span=np.ptp(p,0)
        if span.min()<930 or span.max()>2320:continue
        diags.append((p.mean(0),span,np.sign(np.prod(p[1]-p[0]))))
    lifts=[]
    for i,(m,span,s) in enumerate(diags):
        if any(t!=s and np.linalg.norm(o-m)<90 and abs(ext-span).max()<140 for o,ext,t in diags[:i]):lifts.append(Point(m))
    for k,g in d['elems']:
        if k=='elevator' and 1.1e6<g.area<5.5e6 and all(g.distance(c)>200 for c in lifts):lifts.append(g.centroid)
    return lifts

def carve_lifts(pool,d):
    out=list(pool)
    centers=lift_cars(d)
    for c in centers:
        search=sh.box(c.x-1050,c.y-1050,c.x+1050,c.y+1050)
        hits=[j for j,p in enumerate(out) if p.intersects(search)]
        dominant=next((out[j] for j in hits if out[j].covers(c)),None)
        if dominant is not None and 2.45e6<dominant.area<6.65e6 and dominant.area/dominant.envelope.area>.7:continue
        new=[]
        for j in hits:
            g=out[j]
            if search.intersection(g).area<.01*g.area and g.area<3e6:continue
            for part in sh.get_parts(g.difference(search)):
                if part.geom_type=='Polygon' and part.area>2.8e5 and not part.buffer(-150).is_empty:new.append(part)
        out=[g for j,g in enumerate(out) if j not in hits or (g.area<3e6 and search.intersection(g).area<.01*g.area)]
        if out:
            cut=search.difference(sh.union_all([a for a in out if a.intersects(search)]))
            search=next((g for g in sh.get_parts(cut) if g.contains(c)),search)
        out.extend(new+[search])
    return out

def supplements(pool,d):
    wt,ot=support(d)
    ann=normalized(d)
    filtered=[]
    for p in pool:
        if p.area<2.6e6 and not any(p.contains(c) for _,c in ann):
            w=strength(wt,p)
            if w<.77 and strength(ot,p)>.49:
                if not (p.area>.67e6 and (w>.42 or any(p.distance(q)<380 for _,q in ann))):continue
        filtered.append(p)
    # Recover elongated rooms where the longer closing operation bridged the two walls.
    slim=small_components(material(d,'straight'),720,px=30,axis=True)
    for g in slim:
        if not .55e6<g.area<32e6:continue
        touching=np.flatnonzero(sh.intersects(filtered,g))
        remain=g.difference(sh.union_all([filtered[j] for j in touching]))
        for p in sh.get_parts(remain):
            if p.geom_type!='Polygon' or p.area<.55e6 or p.area<g.area*.38 or p.buffer(-240).is_empty:continue
            w=strength(wt,p)
            if w>.5 and strength(ot,p)<.5 and p.area/p.envelope.area>.47:filtered.append(p)
    return filtered

class Core(Context):
    def __init__(self,d):
        super().__init__(d)
        self.lifts=lift_cars(d)
        self.treads=[Point(x.mean(0)) for k,x,_ in d['parts'] if k=='stairs' and len(x)==2 and 650<np.ptp(x,0).max()<3000 and np.ptp(x,0).min()<40]
        self.steps=sh.STRtree(self.treads)
    def label(self,p,tags):
        if p.area<7.2e6 and any(p.covers(c) for c in self.lifts):return 'ElevatorShaft'
        if tags:return tags[0][0]
        a=p.area/1e6
        if a>2.3 and len(self.steps.query(p,predicate='contains'))>=5:return 'Stairwell'
        v=super().label(p,[])
        if a<1.85 and v in ['Bathroom','Bedroom','Kitchen','Corridor','EquipmentRoom','ElevatorShaft']:
            if any(p.distance(q)<290 for _,q in self.notes):return v
            if any(p.contains(c) for t,c in self.elems if t in ('toilet','bath','gas stove')):return v
            if strength(self.wt,p)<.6 and strength(self.ot,p)<.32:return 'Corridor'
        if v=='ElevatorShaft' and a>5.8:return 'Corridor'
        return v

def predict(d):
    pool=complete(d,recover(d))
    pool=carve_lifts(supplements(pool,d),d)
    return label_all(pool,d,cls=Core,notes=normalized)

def adjacency(d,ps,types):
    base=links(d,ps,types)
    labs=list(map(group,types))
    tree=sh.STRtree(ps)
    arcs=swings(d)
    pivots=[Point(m) for m,e,u,r in arcs]
    doors=list(d['doors'])
    win=list(d['windows'])
    def separation(gs):
        return sh.distance(np.array(ps,dtype=object)[:,None],np.array(gs,dtype=object)[None,:])
    sw,dt,wt=map(separation,[pivots,doors,win])
    def closest(mat,i,j):return np.min(mat[i]+mat[j],initial=100000.)
    edges=set()
    wall,op=support(d)
    # Suppress connections across windows and prefer the best facing lobby.
    for i,j in base:
        pair={labs[i],labs[j]}
        residual=min(closest(sw,i,j),closest(dt,i,j))
        if pair & {'Balcony','Garden'} and pair & {'Bedroom','Kitchen','DiningRoom','LivingRoom'}:
            if residual>480 and closest(wt,i,j)<270:continue
            if residual>580 and 'LivingRoom' not in pair and pair!={'Balcony','Kitchen'}:
                if ps[i].distance(ps[j])>220 or ('Garden' in pair and 'Bedroom' not in pair):continue
        if pair in ({'Bedroom','DiningRoom'},{'Bedroom','LivingRoom'}) and residual>430:continue
        if 'EquipmentRoom' in pair and 'Corridor' in pair and residual>580:
            h=i if labs[i]=='Corridor' else j
            if ps[h].area<1.7e6:continue
        edges.add((i,j))
    # Collect incident rooms along the actual opening with a tolerance for misaligned masks.
    for ix,(m,e,v,r) in enumerate(arcs):
        near=np.flatnonzero(sw[:,ix]<1290)
        rooms=[]
        for j in near:
            poly=ps[j]
            for side in [-1,1]:
                bar=LineString([m+side*v*95,m+side*v*1230]).buffer(r*.36,cap_style='flat')
                hit=bar.intersection(poly).area/bar.area
                if hit<.05:continue
                cost=sw[j,ix]/1100-hit
                if labs[j]=='EquipmentRoom' and r>720:cost+=.52
                rooms.append((cost,int(j),side))
        a=min((t for t in rooms if t[2]<0),default=None)
        b=min((t for t in rooms if t[2]>0),default=None)
        if a and b and a[1]!=b[1] and a[0]+b[0]<.45:
            edges.add(tuple(sorted((a[1],b[1]))))
    # Match fallback door detections on both sides and repair missing access to private rooms.
    for ix,g in enumerate(doors):
        if g.area>6.5e6:continue
        js=np.flatnonzero(dt[:,ix]<435)
        if len(js)<2:continue
        def weight(j):
            return ps[j].distance(g.centroid)-.00016*g.buffer(260).intersection(ps[j]).area
        i,j=sorted(js,key=weight)[:2]
        if i!=j and labs[i]!=labs[j] and not ({labs[i],labs[j]} & {'EquipmentRoom','ElevatorShaft'}) and dt[i,ix]+dt[j,ix]<490:
            edges.add(tuple(sorted((int(i),int(j)))))
    # Select one circulation edge per shaft, ranked by facing length and door evidence.
    for i,p in enumerate(ps):
        if labs[i] not in ('EquipmentRoom','ElevatorShaft','Bathroom','Cloakroom','Bedroom','StudyRoom','Stairwell','Corridor'):continue
        options=[]
        for j in tree.query(p,predicate='dwithin',distance=590):
            if i==j:continue
            j=int(j)
            q=ps[j];a=labs[i];b=labs[j];pair={a,b}
            gap=p.distance(q)
            k=tuple(sorted((i,j)))
            if a=='Corridor':
                if b not in ('LivingRoom','DiningRoom','Corridor','Stairwell','Kitchen','Garden'):continue
                if gap>330 or min(p.area,q.area)<1.25e6:continue
                contact=p.buffer(gap+95).intersection(q.boundary)
                if contact.length<570:continue
                zone=contact.buffer(gap+70)
                ids=wall.query(zone,predicate='intersects')
                thick=sh.length(sh.intersection(wall.geometries[ids],zone)).sum()/contact.length
                if thick<.74 or (gap<135 and thick<1.52):edges.add(k)
                continue
            if a in ('Bathroom','Cloakroom'):
                if b not in ('Bedroom','Corridor','Cloakroom','Bathroom'):continue
            elif b not in ('Corridor','Garden'):continue
            if b=='Garden' and a not in ('ElevatorShaft','Stairwell'):continue
            side=p.buffer(gap+90).intersection(q.boundary).length
            if side<420:continue
            residue=min(closest(dt,i,j),closest(sw,i,j))
            score=(min(2800,side)/2800+.85*(residue<480)+.4*(k in edges)-gap/700+.12*min(3,q.area/3e6))
            options.append((score,k,residue))
        if not options:continue
        options.sort(reverse=True)
        top,k,r=options[0]
        if labs[i] in ('ElevatorShaft','EquipmentRoom','Stairwell'):
            if labs[i]!='Stairwell':
                for _,other,_ in options[1:]:edges.discard(other)
            if top>0 and (labs[i]!='EquipmentRoom' or top>.37):edges.add(k)
        elif not any(i in edge for edge in edges if 'Balcony' not in (labs[edge[0]],labs[edge[1]])) and top>.27:edges.add(k)
    return edges
