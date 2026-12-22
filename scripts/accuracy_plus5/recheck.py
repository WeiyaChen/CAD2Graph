"""Rebuild the graphs from frozen predictions and check against the unmodified v3 evaluator."""
from inputs import *
from extra import ROOT,restricted
from runner import L,bm,GT,export
from types import SimpleNamespace
from src.topology.bot_builder import BotGraphGenerator
from scripts import evaluate_benchmark as ev
import gzip,sys,importlib
def path(i):return ROOT/f'round_{i:02d}'
def polygons(polys,labels,doors):
    ids=list(range(len(polys)))
    generator=BotGraphGenerator([],[])
    generator.rooms=[{'id':i,'label':t} for i,t in enumerate(labels)]
    generator.room_polys=dict(enumerate(polys))
    generator.components=[SimpleNamespace(category='Door',uid=f'Door_{i}',geometry=list(p.exterior.coords)) for i,p in enumerate(doors)]
    edges=generator._calculate_topology()['adjacency'] if doors is not None and len(labels) else {}
    return {'@context':generator.context,'@graph':[{'@id':f'inst:pred_{i}',
        '@type':['bot:Space']+(['bldg:'+labels[i]] if labels and labels[i] else []),
        'geo:asWKT':sh.to_wkt(p,rounding_precision=-1),
        'bot:adjacentZone':[{'@id':f'inst:pred_{j}'} for j in sorted(edges.get(i,[]))]}
            for i,p in enumerate(polys)]}
def materialize(job):
    i,n=job
    d=restricted(n)
    folder=path(i)
    with gzip.open(folder/'predictions'/(n+'.json.gz'),'rt',encoding='utf8') as f:raw=json.load(f)
    pre,post=importlib.import_module(f'r{i:02d}').predict(d)
    assert raw['pre']==export(pre)
    assert raw['post']==export([p for p,t in post]) and raw['types']==[t for p,t in post]
    for stage in ['pre','post']:
        ps=list(sh.from_wkt(raw[stage]))
        assert all(g.is_valid and not g.is_empty and g.geom_type=='Polygon' for g in ps),(i,n,stage)
        labels=[] if stage=='pre' else raw['types']
        graph=polygons(ps,labels,d['doors'] if labels else [])
        if stage=='post' and i>=7:
            pairs=importlib.import_module(f'r{i:02d}').adjacency(d,ps,labels)
            assert all(0<=a<b<len(ps) for a,b in pairs)
            links=collections.defaultdict(set)
            for a,b in pairs:
                links[a].add(b)
                links[b].add(a)
            for j,row in enumerate(graph['@graph']):
                row['bot:adjacentZone']=[{'@id':f'inst:pred_{k}'} for k in sorted(links[j])]
        dest=folder/stage/(n+'.jsonld')
        save(dest,graph)
    return i,n
def check(job):
    i,stage=job
    folder=path(i)
    keys=sorted(read(B/'common/manifest.json')['benchmark_keys'])
    assert len(keys)==len(list((folder/stage).glob('*.jsonld')))==140
    args=({'name':stage,'dir':str(folder/stage)},'output/v3/gt',keys)
    scores={'contour':ev.evaluate_contour(*args,.3,raw=False)}
    if stage=='post':
        scores.update(function=ev.evaluate_type(*args,L,.3),adjacency=ev.evaluate_topology(*args,.3))
    assert all(s['n_drawings']==140 and set(s['per_drawing'])==set(keys) for s in scores.values())
    z=read(folder/'scores.json')
    c=scores['contour']['aggregate']
    assert c['n_gt']==6383
    for field,val in c.items():assert abs(z[stage][field]-val)<1e-9,(job,field,z[stage][field],val)
    for record in read(folder/'detail.json'):
        ct=scores['contour']['per_drawing'][record['key']]
        for field in ['n_sys','n_gt','n_matched','n_covered_gt','miou_matched','one_to_one']:
            assert abs(ct[field]-record[stage][field])<1e-9,(job,record['key'],field)
    if stage=='post':
        t=scores['function']
        assert t['confusion_matrix']==z['cm']
        assert t['n_covered_gt']==c['n_covered_gt']
        a=scores['adjacency']['aggregate']
        assert a['tp']+a['fn']==5992
        scores['breakdown']=ev.e2e_breakdown(t)
        assert scores['breakdown']['n_correct']==z['correct']
    save(folder/('verified_'+stage+'.json'),scores)
    print(i,stage,'verified',c['n_covered_gt'],scores.get('breakdown',''),scores.get('adjacency',{}).get('aggregate',''),flush=True)
if __name__=='__main__':
    rounds=list(map(int,sys.argv[1:]))
    with ProcessPoolExecutor(4) as pool:
        for x,_ in enumerate(pool.map(materialize,[(i,n) for i in rounds for n in names()]),1):
            if x%70==0:print(x,flush=True)
        list(pool.map(check,[(i,s) for i in rounds for s in ['post','pre']]))
