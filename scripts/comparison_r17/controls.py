"""Frozen R17 controls. No calls to language models. Run only on the local project cache."""
from run_adj import *
from src.spatial.classifiers.text_sagee import TextSageeClassifier
from src.enricher.semantic_enricher import SemanticEnricher
from src.experiment.holdout import load_holdout
from src.topology.bot_builder import BotGraphGenerator
from types import SimpleNamespace
from collections import Counter
import r08,copy,io,contextlib,os
DEST=B/'comparison_r17_20261221'
ROOTDIR=Path.cwd()
def route():
    return load_holdout((ROOTDIR/'data/v3/holdout_gtc'),set(KEYS),ROOTDIR/'data/v3/cad2graph_sagee_gtc.labels.json')
ROUTE=route()
CACHE={}
def write(p,v):
    p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(v,ensure_ascii=False,allow_nan=False,separators=(',',':')),'utf8')
def prepare(n,d,ps):
    f=B/'common/e2e_CDT_SAGEE'/(n+'_raw.jsonld')
    elems=[x for x in read(f)['@graph'] if 'bot:Element' in x['@type']]
    for x in elems:x.pop('bot:interfaceOf',None)
    doors=[x for x in elems if 'beo:Door' in x['@type']]
    assert len(d['doors'])==len(doors),(n,len(d['doors']),len(doors))
    gen=BotGraphGenerator([],[])
    gen.rooms=[dict(id=i,label='') for i in range(len(ps))]
    gen.room_polys=dict(enumerate(ps))
    gen.components=[]
    for x in doors+[x for x in elems if x not in doors]:
        typ=next(t[4:] for t in x['@type'] if t.startswith('beo:'))
        w=x['geo:asWKT']
        g=sh.from_wkt(w if isinstance(w,str) else w['@value'])
        if typ=='Door':
            actual=d['doors'][len(gen.components)]
            assert actual.hausdorff_distance(g)<1.,(n,x['@id'])
            g=actual
        gen.components.append(SimpleNamespace(category=typ,uid=x['@id'],geometry=list(g.exterior.coords)))
    topo=gen._calculate_topology()
    graph=polygons(ps,[],[])
    def sid(i):return f'inst:pred_{i}' if isinstance(i,int) else 'inst:'+str(i)
    for i,x in enumerate(graph['@graph']):
        assert x['@id']==sid(i) and x['@type']==['bot:Space']
        x['bot:adjacentZone']=[{'@id':sid(j)} for j in sorted(topo['adjacency'][i])]
        x['bot:containsElement']=[{'@id':v} for v in sorted(topo['containment'][i])]
        x['props:hasArea']=round(ps[i].area/1e6,2)
    for x in doors:
        x['bot:interfaceOf']=[{'@id':sid(j)} for j in topo['interfaces'].get(x['@id'],[])]
    graph['@graph'].extend(elems)
    return graph,{(i,j) for i,v in topo['adjacency'].items() for j in v if i<j},f
def materialize(n):
    fn=n+'.jsonld'; k=bm.drawing_key(fn)
    trace=DEST/'trace'/(n+'.json')
    if trace.exists():return
    d=restricted(n)
    src=directory(17)/'post'/fn
    # Take only WKT from frozen spatial objects, never their final types/edges.
    ps=[sh.from_wkt(x['geo:asWKT']) for x in read(src)['@graph']]
    graph,e0,comp=prepare(n,d,ps)
    svg=Path('input_data/v3/svg')/(n+'.svg')
    from src.io.svg_loader import load_svg
    from src.io.svg_parser import parse_svg_texts
    with contextlib.redirect_stdout(io.StringIO()):
        tree,_=load_svg(str(svg))
        texts=[{'text':v['text'],'point':v['coords']} for v in parse_svg_texts(tree)]
        sem=SemanticEnricher(graph,texts)
        inp=dict(contours=sem._build_contours(),texts=sem._build_texts(),components=sem._build_components())
        cfg=ROUTE[k]; fold=cfg['fold']
        if fold not in CACHE:
            CACHE[fold]=TextSageeClassifier(weights=cfg['weights'],labels=cfg['labels'],norm=cfg['norm'])
        m=CACHE[fold]
        assert Path(m.sagee.weights)==Path(cfg['weights']) and m.sagee.min_confidence==0
        def first(pred):
            out={}
            for x in pred:
                if x.types:out.setdefault(x.contour_id,x.types[0])
            return [out.get(c.id) for c in inp['contours']]
        tx=first(m.text.classify(**inp))
        sg=first(m.sagee.classify(**inp))
        assert not m.sagee.last_error and len(sg)==len(ps) and all(sg)
    ann=r08.normalized(d)
    norm=[next((t for t,q in ann if p.contains(q)),None) for p in ps]
    cascade=lambda labs:[a or b for a,b in zip(labs,sg)]
    core=r08.Core(d)
    fixed=[core.label(p,[(t,q) for t,q in ann if p.contains(q)]) for p in ps]
    labels={'text':tx,'sage':sg,'cascade':cascade(tx),'norm':norm,'norm_sage':cascade(norm),'fixed_core':fixed}
    hashes={}
    def emit(tag,result):
        file=DEST/tag/fn
        write(file,result);hashes[tag]=sha(file)
    emit('unlabelled',graph)
    # Keep identical geometry and identical pre-classification edges in all controls.
    def output(tag,ts,links):
        g=polygons(ps,[],[])
        for i,(node,t) in enumerate(zip(g['@graph'],ts)):
            if t:node['@type'].append('bldg:'+t)
        for i,j in sorted(links):
            assert 0<=i<j<len(ps)
            for a,b in ((i,j),(j,i)):g['@graph'][a]['bot:adjacentZone'].append({'@id':f'inst:pred_{b}'})
        emit(tag,g)
    for tag,ts in labels.items():output(tag,ts,e0)
    # Only the graph-builder comparison receives the selected system's frozen labels.
    ref=read(src)['@graph']
    ts=[x['@type'][1].split(':',1)[1] for x in ref]
    e8=r08.adjacency(d,ps,ts)
    output('original',ts,e0)
    output('builder8',ts,e8)
    for tag in ['original','builder8']:
        a=read(DEST/tag/fn)['@graph']
        assert len(a)==len(ref) and all(all(x[k]==y[k] for k in ['@id','geo:asWKT','@type']) for x,y in zip(a,ref))
    write(trace,dict(key=k,fold=fold,weights=cfg['weights_sha256'],rooms=len(ps),sources={str(p):sha(p) for p in [src,comp,svg,filename(n)]},
                     graphs=hashes,assigned={tag:sum(bool(t) for t in labs) for tag,labs in labels.items()}))
if __name__=='__main__':
    import sys
    selected=names()[:int(sys.argv[1])] if len(sys.argv)>1 else names()
    if len(selected)==1:materialize(selected[0])
    else:
        with ProcessPoolExecutor(5) as pool:
            for i,_ in enumerate(pool.map(materialize,selected),1):
                if i%10==0:print('verified and saved',i,flush=True)
