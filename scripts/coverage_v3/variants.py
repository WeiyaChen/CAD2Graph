"""Successive recovery passes. Never use labels or estimates from annotated drawings."""
from prepare import *
from native import faces,split
from src.spatial.contours.filters import SpaceShapeFilter
def previous(i,n):
    return tuple([g for g,_ in load_system_spaces(str(R/f'trial_{i:02}'/stage/(n+'.jsonld')))] for stage in ['initial','final'])
def add_only(before,after,cands,d,minimum=2.,width=600,erode=250):
    # Difference against both initial and split polygons. Only minor boundary jitter is allowed.
    flt=SpaceShapeFilter(min_area_mm2=minimum*1e6,min_width_mm=width,erode_mm=erode)
    blockers=[sh.make_valid(g) if not g.is_valid else g for g in before+after]
    footprint=sh.union_all(blockers)
    new=[]
    for p in cands:
        if not p.is_valid or p.area==0:continue
        if not footprint.is_empty and p.intersection(footprint).area>0.05*p.area:continue
        clipped=p.difference(footprint)
        if clipped.geom_type!='Polygon' or clipped.is_empty or flt.check(clipped) is not None:continue
        if any(g.intersection(clipped).area>1e-4 for g in new):continue
        new.append(clipped)
    return before+new,after+split(new,d['ann'])
def predict(idx,d):
    a,b=previous(idx-1,d['name'])
    if idx==2:
        return add_only(a,b,faces(d,close=300),d)
    if idx==3:
        return add_only(a,b,faces(d,close=180,minimum=1.,width=550,erode=225),d,1.,550,225)
    raise ValueError(idx)
