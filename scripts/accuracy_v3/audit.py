"""Check frozen source provenance, overlaps and matching-rule dependence without additional prediction calls."""
from validate import *
from scripts.coverage_v3.verify import rule
import csv,platform,cv2
def table(dest,rows):
    with dest.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def source_check(n):
    row=dict(name=n)
    cache=load(n)
    z=read(ARCHIVE/F/'CDT/manifest.json')['completed'][n]
    assert z['mapping_sha256']==sha(ARCHIVE/F/'normalization'/(n+'.json'))
    f=frozen(F)/(n+'.jsonld')
    assert z['output_sha256'][f.relative_to(ARCHIVE/F/'CDT').as_posix()]==sha(f)
    assert sha(Path('input_data/v3/svg')/(n+'.svg'))==read(ARCHIVE/F/'normalization'/(n+'.json'))['svg_sha256']
    for k,v in cache['hashes'].items():assert sha(Path(k))==v
    before=[p for p,_ in load_system_spaces(str(R/'trial_01/initial'/(n+'.jsonld')))]
    after=[p for p,_ in load_system_spaces(str(R/'trial_01/final'/(n+'.jsonld')))]
    excess=sh.union_all(after).difference(sh.union_all(before)).area
    assert excess<1.
    row['earlier_css_outside_mm2']=excess
    for stage in ['pre','post']:
        poly=[p for p,_ in load_system_spaces(str(path(3)/stage/(n+'.jsonld')))]
        if len(poly):
            i,j=sh.STRtree(poly).query(poly)
            pairs=[poly[x].intersection(poly[y]).area for x,y in zip(i,j) if x<y]
        else:pairs=[]
        row[stage+'_intersections_over_1mm2']=sum(a>1 for a in pairs)
        row[stage+'_area_m2']=sum(p.area for p in poly)/1e6
    return row
def thresholds(t):
    args=({'name':'round_03','dir':str(path(3)/'post')},'output/v3/gt',sorted(read(B/'common/manifest.json')['benchmark_keys']))
    with rule(t):
        z=dict(function=ev.evaluate_type(*args,L,t),adjacency=ev.evaluate_topology(*args,t))
    assert all(s['n_drawings']==140 for s in z.values())
    save(path(3)/f'strict_{int(100*t)}.json',z)
    b=ev.e2e_breakdown(z['function'])
    if t!=.7:assert b['n_covered']==round(read(path(3)/'scores.json')['post']['strict'+str(int(t*100))]*6383)
    return dict(match=t,**b,macro_f1=z['function']['aggregate']['macro_f1'],adjacency_f1=z['adjacency']['aggregate']['f1'])
if __name__=='__main__':
    ev.validate_sagee_provenance(dict(dir=str(B/'common/e2e_CDT_SAGEE'),name='CDT_SAGEE'),'output/v3/gt','data/v3/cad2graph_sagee_gtc.labels.json',('sample',),str(Path.cwd()),Path('data/v3/holdout_gtc'))
    for i in range(1,4):
        r=read(path(i)/'scores.json')
        for k,h in r['files'].items():assert sha(Path(__file__).parent/k)==h
        assert (i==3)==r['stop']
    assert not path(4).exists()
    with ProcessPoolExecutor(5) as ex:
        jobs=[ex.submit(thresholds,t) for t in (.3,.5,.7)]
        checks=list(ex.map(source_check,names()))
        results=[j.result() for j in jobs]
    table(ROOT/'integrity.csv',checks)
    table(ROOT/'strict.csv',results)
    print('pairs with >1 sq mm overlap',sum(x['pre_intersections_over_1mm2'] for x in checks),sum(x['post_intersections_over_1mm2'] for x in checks))
    print(results)
    save(ROOT/'audit.json',dict(frozen_source_count=len(read(ROOT/'sources.json')),drawings_verified=len(checks),fold_provenance=True,
        maximum_extra_area_mm2=max(x['earlier_css_outside_mm2'] for x in checks),software={'python':platform.python_version(),'opencv':cv2.__version__,'numpy':np.__version__,'shapely':sh.__version__},
        gt_hashes={k:sha(v) for k,v in GT.items() if k in read(B/'common/manifest.json')['benchmark_keys']}))
