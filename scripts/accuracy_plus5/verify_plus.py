"""Check reference files, prediction integrity and stricter IoU scoring."""
from recheck import *
from extra import BASE
from scripts.coverage_v3.verify import rule
from audit import table
import csv,cv2,platform
def thresholds(job):
    i,t=job
    args=({'name':f'round_{i:02d}','dir':str(path(i)/'post')},'output/v3/gt',sorted(read(B/'common/manifest.json')['benchmark_keys']))
    with rule(t):
        z=dict(function=ev.evaluate_type(*args,L,t),adjacency=ev.evaluate_topology(*args,t))
    assert all(s['n_drawings']==140 for s in z.values())
    save(path(i)/f'strict_{int(100*t)}.json',z)
    b=ev.e2e_breakdown(z['function'])
    if t!=.7:assert b['n_covered']==round(read(path(i)/'scores.json')['post']['strict'+str(int(t*100))]*6383)
    return dict(round=i,match=t,**b,macro_f1=z['function']['aggregate']['macro_f1'],adjacency_f1=z['adjacency']['aggregate']['f1'])

def verify(n):
    fields=load(n)['hashes']
    for k,h in fields.items():assert sha(Path(k))==h
    report=[]
    for i in range(4,9):
        data=dict(name=n,round=i)
        for stage in ['pre','post']:
            f=path(i)/stage/(n+'.jsonld')
            ps=[p for p,_ in load_system_spaces(str(f))]
            if not ps:
                data[stage+'_overlap_count']=0
                continue
            a,b=sh.STRtree(ps).query(ps)
            areas=[ps[x].intersection(ps[y]).area for x,y in zip(a,b) if x<y]
            data[stage+'_overlap_count']=sum(s>1 for s in areas)
        report.append(data)
    return report
if __name__=='__main__':
    assert not path(9).exists()
    original=read(BASE/'manifest.json')
    for k,h in {**original['project_dependencies'],**original['hashes']}.items():assert sha(Path(k))==h,k
    a=read(BASE/'audit.json')
    for k,h in a['gt_hashes'].items():assert sha(GT[k])==h
    ev.validate_sagee_provenance(dict(dir=str(B/'common/e2e_CDT_SAGEE'),name='CDT_SAGEE'),'output/v3/gt','data/v3/cad2graph_sagee_gtc.labels.json',('sample',),str(Path.cwd()),Path('data/v3/holdout_gtc'))
    for i in range(4,9):
        s=read(path(i)/'scores.json')
        for k,h in s['files'].items():assert sha(Path(__file__).parent/k)==h
        assert s['stop']==(i==8)
    with ProcessPoolExecutor(4) as pool:
        tasks=[pool.submit(thresholds,(i,t)) for i in (7,8) for t in (.3,.5,.7)]
        rows=[x for r in pool.map(verify,names()) for x in r]
        results=[f.result() for f in tasks]
    for row in results:print(row,flush=True)
    table(ROOT/'strict.csv',results)
    table(ROOT/'integrity.csv',rows)
    print('overlap',sum(r['pre_overlap_count'] for r in rows),sum(r['post_overlap_count'] for r in rows))
    save(ROOT/'audit.json',dict(benchmark=sha(B/'common/manifest.json'),software=dict(python=platform.python_version(),opencv=cv2.__version__,numpy=np.__version__,shapely=sh.__version__),gt_hashes=a['gt_hashes'],prior_manifest=sha(BASE/'manifest.json'),raw_input_hashes=read(BASE/'sources.json'),replayed_drawings=len(rows),verified_folds=True))
