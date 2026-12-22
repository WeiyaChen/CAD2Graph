"""Extend a short tagged corridor along a clear wall channel and reunite separated fragments."""
from r14 import *
import r13,r14
def stretch(d,items):
    ann=normalized(d)
    anchors=[(k,q) for k,q in ann if group(k)==HALL]
    if not anchors:return items
    lines=architectural(d,swings(d))
    if not lines:return items
    sample=r13.local_map(lines)
    for key,q in anchors:
        found=[i for i,(g,t) in enumerate(items) if t==HALL and g.distance(q)<75]
        if not found:continue
        i=max(found,key=lambda j:items[j][0].area)
        p=items[i][0];public=key=='PublicCorridor'
        if p.area>(18e6 if public else 10.8e6) or (p.area>7e6 and p.area/p.envelope.area<.48):continue
        res=r13.ribbons(sample,q,public)
        if not res:continue
        score,g,axis=res
        if score<1.59 or g.intersection(p).area<1.e6:continue
        if g.difference(p).area<1.35e6:continue
        if any(g.contains(c) and group(k)!=HALL for k,c in ann):continue
        # Keep rooms behind a wall and all competing room labels.
        fixed=[];clipped=[]
        for j,(room,t) in enumerate(items):
            if j==i:continue
            overlap=g.intersection(room).area
            if not overlap or t not in OPEN:fixed.append((room,t));continue
            if t==HALL:
                if overlap<room.area*.29 or any(room.contains(c) and group(k)==HALL for k,c in ann):
                    fixed.append((room,t));continue
                if room.distance(g)<55 and room.area-overlap<4.7e6:g=sh.union(g,room);continue
                fixed.append((room,t));continue
            if overlap>room.area*.47:fixed.append((room,t));continue
            clipped.append((room,t))
        h=g.union(p)
        touched=[x for x,k in fixed if h.intersects(x)]
        if touched:h=h.difference(sh.union_all(touched))
        h=max(parts(h),key=lambda a:p.intersection(a).area,default=None)
        if h is None or h.area-p.area<1.e6:continue
        if h.intersection(p).area<.97*p.area:continue
        if any(x.difference(h).geom_type!='Polygon' for x,k in clipped):continue
        items=conflict_free(fixed+[(h,HALL)]+[(x.difference(h),k) for x,k in clipped])
    return items
def restore(d,items):
    ann=normalized(d)
    for _ in range(4):
        ps=[g for g,t in items];ts=[t for g,t in items]
        paths=visible(d,ps)
        tags=[set(k for k,c in ann if group(k)==HALL and p.contains(c)) for p in ps]
        possible=[]
        for (i,j),(side,clear,short) in paths.items():
            if ts[i]!=HALL or ts[j]!=HALL or (tags[i] and tags[j]):continue
            p,q=ps[i],ps[j]
            size=p.area+q.area
            if clear<640 or clear<.53*side or short<470 or p.distance(q)>150:continue
            if size>(28e6 if 'PublicCorridor' in tags[i]|tags[j] else 15e6):continue
            if min(p.area,q.area)<.32e6:continue
            possible.append((clear,i,j))
        if not possible:break
        used=set();new=[]
        for clear,i,j in sorted(possible,reverse=True):
            if i in used or j in used:continue
            joint=ps[i].union(ps[j])
            if joint.geom_type!='Polygon':joint=joint.buffer(105,join_style=2).buffer(-105,join_style=2)
            if joint.geom_type!='Polygon':continue
            new.append((joint,HALL));used.update([i,j])
        if not new:break
        items=conflict_free([r for i,r in enumerate(items) if i not in used]+new)
    return items
def predict(d,old):return restore(d,stretch(d,r12.predict(d,old)))
adjacency=r14.adjacency
