"""One-variable-at-a-time diagnostics on the unmodified CDT front end. No tuning of the stopped variant."""
from trial import *
from src.spatial.contours.cdt import CDTContourExtractor
from shapely.strtree import STRtree
from collections import Counter
from src.spatial.contours.filters import SpaceShapeFilter
class IndexedCDT(CDTContourExtractor):
    # Only cull opening envelopes impossible to reach from the first endpoint;
    # the original code performs both distance and orientation tests.
    def _is_parallel_and_close(self,edge,polygons,wall_lines):
        if not polygons:return False
        x,y=edge.coords[0];r=self.virtual_blocker_dist_tol_mm+1e-5
        found=self.idx.query(sh.box(x-r,y-r,x+r,y+r))
        return bool(len(found)) and super()._is_parallel_and_close(edge,[polygons[i] for i in found],wall_lines)
def variant(d,area,dist,angle):
    e=IndexedCDT(min_area_mm2=area*1e6,virtual_blocker_dist_tol_mm=dist,virtual_blocker_angle_tol_deg=angle)
    e.idx=STRtree(d['doors']+d['windows'])
    geom=e.extract(walls=d['walls'],doors=d['doors'],windows=d['windows'])
    return [Polygon(p.geometry) for p in geom]
def grid():
    return [(v,300,0) for v in (.5,1,1.5,2,3)]+[(2,v,0) for v in (150,200,400,500)]+[(2,300,v) for v in (2,5,10,15)]
def one(n):
    path=R/'sensitivity'/('detail')/(n+'.json')
    if path.exists():return read(path)
    d=data(n)
    ref=gt(n)
    records=[]
    for area,dist,angle in [(2,300,0)]+[x for x in grid() if x!=(2,300,0)]:
        ps=variant(d,area,dist,angle)
        if (area,dist,angle)==(2,300,0):
            assert len(ps)==len(d['initial']) and all(p.equals_exact(q,1e-6) or p.equals(q) for p,q in zip(ps,d['initial'])),(n,len(ps),len(d['initial']))
        records.append(dict(min_area_m2=area,dist_mm=dist,angle_deg=angle,**metrics(ps,ref)))
    save(path,records)
    return records
if __name__=='__main__':
    out=R/'sensitivity'
    aggregate=[]
    with ProcessPoolExecutor(6) as ex:
        records=[]
        for i,r in enumerate(ex.map(one,names()),1):
            records.append(r)
            if i%10==0:print(i,flush=True)
    assert len(records)==140
    for area,dist,angle in grid():
        items=[r for group in records for r in group if (r['min_area_m2'],r['dist_mm'],r['angle_deg'])==(area,dist,angle)]
        assert len(items)==140
        a=pool(items)
        if (area,dist,angle)==(2,300,0):assert a==read(R/'trial_00/score.json')['initial']
        row=dict(min_area_m2=area,dist_mm=dist,angle_deg=angle,**a)
        aggregate.append(row)
        print(area,dist,angle,a['n_sys'],a['n_covered_gt'],round(100*a['coverage'],3),round(100*a['miou_matched'],3),flush=True)
    table(out/'cdt.csv',aggregate)
    save(out/'cdt.json',aggregate)
