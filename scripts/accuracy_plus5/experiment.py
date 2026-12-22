"""Five further development runs. Reuse the frozen scorer, with disjoint prediction and evaluation stages."""
from runner import *
from scripts.evaluate_benchmark import _pool_contour
from extra import ROOT, restricted
def process(job):
    i,n,folder=job
    d=restricted(n)
    method=importlib.import_module('r%02d'%i)
    pre,post=method.predict(d)
    out=dict(pre=export(pre),post=export([g for g,t in post]),types=[t for g,t in post])
    with gzip.open(folder/'predictions'/(n+'.json.gz'),'wt',encoding='utf8') as f:json.dump(out,f)
    return n

def evaluate(job):
    n,folder=job
    with gzip.open(folder/'predictions'/(n+'.json.gz'),'rt',encoding='utf8') as f:out=json.load(f)
    return assess((n,list(sh.from_wkt(out['pre'])),list(zip(sh.from_wkt(out['post']),out['types']))))
def run(i,pool):
    folder=ROOT/f'round_{i:02d}'
    if (folder/'scores.json').exists():return read(folder/'scores.json')
    assert 4<=i<=8
    if i>4:assert (ROOT/f'round_{i-1:02d}/scores.json').exists()
    (folder/'predictions').mkdir(exist_ok=True,parents=True)
    keys=names()
    if not all((folder/'predictions'/(n+'.json.gz')).is_file() for n in keys):
        assert not any((folder/'predictions').glob('*.gz'))
        keys=list(pool.map(process,[(i,n,folder) for n in keys]))
    assert len(keys)==len(set(keys))==140
    rows=list(pool.map(evaluate,[(n,folder) for n in keys]))
    assert len(rows)==len(set(x['key'] for x in rows))==140
    cm=np.sum([x['cm'] for x in rows],0)
    assert cm.sum()==6383
    metrics=bm.metrics_from_cm(cm)
    def aggregate(k):
        z=_pool_contour([r[k] for r in rows])
        for key in ['strict50','strict30']:z[key]=sum(r[k][key] for r in rows)/6383
        return z
    pre=aggregate('pre');post=aggregate('post')
    correct=int(cm.trace())
    assert abs(correct/6383-metrics['accuracy'])<1e-10
    stop=i==8
    z=dict(round=i,description=importlib.import_module('r%02d'%i).__doc__,pre=pre,post=post,correct=correct,
           accuracy=metrics['accuracy'],macro_f1=metrics['macro_f1'],conditional=correct/post['n_covered_gt'],
           stop=stop,cm=cm.tolist(),files={p.name:sha(p) for p in Path(__file__).parent.glob('*.py')},utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
    save(folder/'detail.json',rows)
    save(folder/'scores.json',z)
    return z
if __name__=='__main__':
    with ProcessPoolExecutor(4) as ex:
        for i in map(int,sys.argv[1:]):
            z=run(i,ex)
            print(i,[(k,*[round(z[k][j]*100,2) for j in ['coverage','miou_matched','strict50','one_to_one']],z[k]['n_sys']) for k in ['pre','post']],z['correct'],[round(z[k]*100,2) for k in ['accuracy','conditional','macro_f1']],z['stop'],flush=True)
            if z['stop']:break
