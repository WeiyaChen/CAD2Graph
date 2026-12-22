"""Remove swing strokes and infer wall-aligned living and dining areas, retaining the remaining passage."""
from circulation import *
def coords(g):
    v=g.simplify(115)
    bounds=np.array(g.bounds).reshape(2,2)
    corners=np.array(v.exterior.coords)
    def axis(i):
        z=corners[:,i];dist=abs(np.diff(corners[:,1-i]))
        values=sorted(list((z[1:]+z[:-1])[dist>420]/2)+list(bounds[:,i]))
        groups=[]
        for x in values:
            if not groups or x-groups[-1][0]>165:groups.append([])
            groups[-1].append(x)
        return np.array([np.mean(a) for a in groups])
    return axis(0),axis(1)
def smooth(g):
    h=g.buffer(170,join_style='mitre').buffer(-340,join_style='mitre').buffer(170,join_style='mitre')
    if h.geom_type=='Polygon' and h.area>.84*g.area:return h
    return g
def rectangle(g,point,cat,others,axes):
    ranges=[]
    a,b=(2500,5900) if cat==LIVING else (1440,4890)
    for px,axis in zip(point.coords[0],axes):
        candidates=[(x,y) for x in axis if x<px+120 for y in axis if y>px-120 and a*.77<y-x<b*1.16]
        if not candidates:return None
        ranges.append(candidates)
    rects=np.array([(x,y,u,v) for x,u in ranges[0] for y,v in ranges[1]])
    lo=rects[:,:2];hi=rects[:,2:];dims=hi-lo
    widths=np.min(dims,1);lengths=np.max(dims,1)
    score= -np.abs(np.log(lengths/widths/1.19))*.74
    score-=np.abs(np.log(widths*lengths/(16e6 if cat==LIVING else 8.6e6)))*.58
    score-=np.linalg.norm(((hi+lo)/2-np.array(point.coords)[0])/dims,axis=1)*.95
    for t,q in others:
        if q.equals(point):continue
        inside=((lo+90<q.coords[0])&(hi-90>q.coords[0])).all(1)
        score-=np.where(inside,2.5 if t==HALL else 6.,0.)
    ix=np.argsort(-score)[:55]
    boxes=sh.box(*rects[ix].T)
    fit=sh.area(sh.intersection(boxes,g))/sh.area(boxes)
    support=sh.length(sh.intersection(sh.boundary(boxes),g.boundary.buffer(145)))/sh.length(boxes)
    cost=score[ix]-6*(1-fit)+1.3*support
    j=np.argmax(cost)
    if fit[j]<.72 or cost[j]<-1.75:return None
    return boxes[j]
def rooms(g,prior,notes):
    if any(t not in OPEN for t,q in notes):return
    if any(t!=HALL for p,t in prior) and not notes:return
    active=[(k,q) for k,q in notes if k in (LIVING,DINING)]
    if any(not any(k==t for k,q in active) for p,t in prior if t!=HALL and p.area>2.4e6):return
    poly=smooth(g)
    if not active:
        if len(prior)>=2 and g.area<45e6:return [(poly,HALL)]
        return
    if len(active)>2 or len({t for t,c in active})<len(active):return
    axes=coords(poly)
    result=[]
    for t,c in sorted(active,key=lambda a:a[0]!=LIVING):
        rect=rectangle(poly,c,t,notes,axes)
        if rect is None:return
        h=rect.intersection(poly)
        geom=max(parts(h,1.6e6),key=lambda x:x.area,default=None)
        if geom is None or geom.distance(c)>160:return
        result.append((geom,t))
        poly=poly.difference(geom)
    for q in parts(poly,1.1e6):
        if q.buffer(-330).is_empty:continue
        result.append((q,HALL))
    return result
def predict(d,old):
    return rebuild(d,old,swings(d),rooms)
adjacency=r08.adjacency
