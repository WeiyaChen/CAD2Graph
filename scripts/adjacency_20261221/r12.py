"""Separate stair flights from elevator lobbies and guard uncertain links with access evidence."""
from r11 import *
import r11
def previous(r,d):
    return [(g,group(ts[0])) for g,ts in load_system_spaces(str(HERE/f'round_{r:02d}'/'post'/(d['case']+'.jsonld')))]
def strokes(d):
    return [Point(x.mean(0)) for k,x,_ in d['parts'] if k=='stairs' and len(x)==2 and 725<np.ptp(x,0).max()<2600 and np.ptp(x,0).min()<35]
def staircase(g,steps,notes):
    cands=[c for c in steps if g.contains(c)]
    if len(cands)<6 or g.area<9e6:return
    possible=[]
    for axis in (0,1):
        for v in coords(g)[axis]:
            for sign in (1,-1):
                a=[-1e7,-1e7];b=[1e7,1e7]
                if sign==1:b[axis]=v
                else:a[axis]=v
                bounds=sh.box(*a,*b)
                pts=sum(bounds.contains(q) for q in cands)
                if pts<.86*len(cands):continue
                area=g.intersection(bounds)
                if area.geom_type!='Polygon' or area.area<5.4e6:continue
                other=g.difference(bounds)
                if other.geom_type!='Polygon' or other.area<2.e6:continue
                if any(area.contains(t) for t in notes):continue
                dims=np.sort(np.diff(np.array(area.bounds).reshape(2,2),axis=0)[0])/1000
                if dims[0]<1.75 or dims[0]>3.8 or dims[1]>8.8:continue
                val=area.area/area.envelope.area + .65*other.area/other.envelope.area - .23*abs(dims[0]-2.55)
                if val>1.15:possible.append((val,[(area,'Stairwell'),(other,HALL)]))
    if possible:return max(possible,key=lambda x:x[0])[1]

def refine(d,items):
    ann=normalized(d)
    steps=strokes(d)
    out=[]
    for p,t in items:
        if t in (HALL,'Stairwell') and p.area>8e6:
            notes=[q for k,q in ann if group(k)==HALL and p.contains(q)]
            changed=staircase(p,steps,notes)
            if changed:
                out.extend(changed);continue
        if t==HALL and p.area>6e6:
            pieces=list(parts(p.buffer(-275,join_style='mitre'),.5e6))
            if len(pieces)>1:
                grown=[s for g in pieces for s in parts(g.buffer(277,join_style='mitre').intersection(p),1.25e6)]
                if sum(g.area for g in grown)>.84*p.area and len(grown)>1:
                    out.extend((s,HALL) for s in grown);continue
        out.append((p,t))
    return conflict_free(out)

def predict(d,old):
    return refine(d,r11.predict(d,old))

def adjacency(d,ps,types):
    base=r11.adjacency(d,ps,types)
    ann=normalized(d)
    tagged=[any(p.contains(c) and group(k)==t for k,c in ann) for p,t in zip(ps,types)]
    arcs=[Point(m) for m,e,u,r in swings(d)]
    def distances(gs):return sh.distance(np.array(ps,dtype=object)[:,None],np.array(gs,dtype=object)[None,:])
    s=distances(arcs);v=distances(d['doors'])
    def evidence(i,j):
        return min((s[i]+s[j]).min(initial=1e5),(v[i]+v[j]).min(initial=1e5))
    out=set()
    for i,j in base:
        a,b=types[i],types[j];pair={a,b}
        p,q=ps[i],ps[j]
        res=evidence(i,j)
        weak=res>450
        if HALL in pair:
            ids=[z for z in (i,j) if types[z]==HALL]
            if any(not tagged[z] and ps[z].area<5.8e6 for z in ids) and res>265:continue
            if any(ps[z].area<2.5e6 for z in ids) and weak:continue
            if a==b and weak and min(p.area,q.area)<6.e6:continue
            if 'EquipmentRoom' in pair and res>395:continue
            if 'Kitchen' in pair and weak and p.distance(q)>60:continue
        if pair=={'Bedroom','Balcony'} and weak:
            private=i if a=='Bedroom' else j
            contact=p.buffer(350).intersection(q.boundary).length
            if contact<1700 or p.distance(q)>205:continue
        if pair in ({'Bedroom','LivingRoom'},{'Bedroom','DiningRoom'}) and weak:continue
        if any(t in ('Balcony','Garden') and not tagged[z] and ps[z].area<1.8e6 for z,t in ((i,a),(j,b))):continue
        out.add((i,j))
    return out
