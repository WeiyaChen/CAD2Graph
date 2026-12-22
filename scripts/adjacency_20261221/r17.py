"""Constrain multiply connected private rooms and small service spaces using physical access evidence."""
from r16 import *
import r16
def adjacency(d,ps,ts):
    edges=r16.adjacency(d,ps,ts)
    doors,swung=door_hits(d,ps)
    near=[set() for p in ps]
    for i,j in edges:near[i].add(j);near[j].add(i)
    ann=normalized(d)
    tags=[any(group(k)==t and p.contains(q) for k,q in ann) for p,t in zip(ps,ts)]
    private={'Bedroom','Cloakroom','Bathroom'}
    lifts={'ElevatorShaft','Stairwell','EquipmentRoom'}
    options={'Bathroom':{'Bedroom',HALL,'Cloakroom'},'EquipmentRoom':{HALL,'Garden'},
             'Cloakroom':{'Bathroom','Bedroom'},'ElevatorShaft':{HALL,'Garden','Stairwell'},
             'Garden':{LIVING,DINING,HALL,'Stairwell','ElevatorShaft'}}
    def confirmed(i,j):
        return tuple(sorted((i,j))) in doors
    def strength(i,j):
        e=tuple(sorted((i,j)))
        g,h=ps[i],ps[j]
        contact=g.buffer(355).intersection(h.boundary).length
        return (1.5*(e in swung)+doors.get(e,0)+.60*tags[j]+.00028*min(2300,contact)-
            .0013*g.distance(h)+.12*min(6,len(near[j]))+.65*(ts[j] in options.get(ts[i],{})))
    def reasonable(i,j):
        t,b=ts[i],ts[j]
        p,q=ps[i],ps[j]
        a=p.area*1.e-6
        if t in options and b not in options[t]:
            if t=='Cloakroom' and b==HALL and any(ts[k] in private for k in near[i]):return False
            if t in lifts and b in private|{'Kitchen',LIVING,DINING}:return False
            if t=='Bathroom' and b not in private|{HALL}:return False
            if not confirmed(i,j):return False
        if t in ('Bathroom','EquipmentRoom','ElevatorShaft','Bedroom','Kitchen'):
            rivals=[k for k in near[i] if k!=j and (t in ('Bathroom','EquipmentRoom','ElevatorShaft') or (b==HALL and ts[k]==HALL))]
            if rivals and any(strength(i,k)>strength(i,j)+.26 for k in rivals):return False
        if t=='ElevatorShaft' and a<2.95 and b==HALL and not confirmed(i,j):return False
        if t==HALL and b in lifts and len(near[i])>4 and not tags[i] and not confirmed(i,j):return False
        if t==LIVING and a<8.5 and not confirmed(i,j):return False
        if t=='Garden' and a<2.95 and not confirmed(i,j):return False
        if t=='Kitchen' and a<2.95 and not confirmed(i,j):return False
        if t==HALL and len(near[i])<4 and not confirmed(i,j) and p.area/p.envelope.area>.65:return False
        return True
    out={(i,j) for i,j in edges if reasonable(i,j) and reasonable(j,i)}
    for i,p in enumerate(ps):
        if ts[i]!='Kitchen' or not tags[i] or any(i in e and DINING in (ts[e[0]],ts[e[1]]) for e in out):continue
        for j,q in enumerate(ps):
            if ts[j]!=DINING or q.area<4.e6 or p.distance(q)>365:continue
            if p.buffer(470).intersection(q.boundary).length>1770:out.add(tuple(sorted([i,j])))
    return out
