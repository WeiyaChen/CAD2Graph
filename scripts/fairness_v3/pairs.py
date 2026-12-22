"""Frozen v3 outputs. Apply the same CSS algorithm without changing production settings."""
import argparse,contextlib,copy,hashlib,io,json,os,sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from scripts.run_text_sagee_benchmark import (read,spaces,labels,replay_predictions,
    geometry_signature as geometry,adjacency_signature as edges,text_first_predictions,
    SemanticEnricher,GraphEnrichmentPipeline,evaluator,LabelSpace,fold_label)
from src.enricher.geometry_enricher import GeometryEnricher
from src.enricher.topology_enricher import TopologyEnricher
from src.enricher.acd_processor import ACDProcessor
from vlm import BASE,save,sha
B=BASE.parent
M={'Qwen':'Qwen3.7-Plus','Flash':'DeepSeek-V4-Flash-0731'}
METHODS=['Text','SAGEE','Cascade',*M]
CONTS=['CDT','VecFloorSeg']
GT=Path('output/v3/gt')
L=Path('data/v3/cad2graph_sagee_gtc.labels.json')
def digest(p):return sha(p.read_bytes())
def h(g):return sha(json.dumps(g,ensure_ascii=False,sort_keys=True).encode())
def targets(g):
    op=ACDProcessor(g)
    return {k for k,n in spaces(g).items() if op._is_composite_space(n)}
def anchors(g):
    return {k:n.get('props:textAnchors',[]) for k,n in spaces(g).items()}
class SharedCSS(ACDProcessor):
    """External trigger IDs per drawing. The splitter and child assignment are unchanged."""
    def __init__(self,g,mask):
        super().__init__(g)
        self.mask=mask
    def _is_composite_space(self,n):
        return n.get('@id') in self.mask
class EnableForTest:
    supports_composite_split=True
def run(i):
    cont,name=i
    root=BASE/'paired'/cont
    trace=root/'trace'/(name+'.json')
    if trace.exists():return
    sources={}
    def load(p):
        sources[p.as_posix()]=digest(p)
        return read(p)
    common=B/'common'
    sf=common/f'e2e_{cont}_SAGEE'
    tf=common/f'e2e_{cont}_TextMatching'
    raw=load(sf/(name+'_raw.jsonld'))
    sage=load(sf/(name+'.jsonld'))
    text=load(tf/(name+'.jsonld'))
    prov=load(sf/(name+'_provenance.json'))
    assert not any(labels(n) for n in spaces(raw).values())
    tx,sg=replay_predictions(text,sage)
    pre={}
    data={}
    outputs={}
    def emit(method,mode,result):
        path=root/(method+'_'+mode)/(name+'.jsonld')
        save(path,result)
        outputs[path.relative_to(root).as_posix()]=digest(path)
    with contextlib.redirect_stdout(io.StringIO()):
        for m,items in [('Text',tx),('SAGEE',sg),('Cascade',text_first_predictions(tx,sg))]:
            graph=copy.deepcopy(raw)
            SemanticEnricher(graph,[])._apply_predictions(items)
            pre[m]=GeometryEnricher(graph).enrich()
        for m,full in M.items():
            d=B/'anchored_evidence_20261214'/full/cont
            p=d/f'ablation_acd_off_{cont}_FullEvidence'/(name+'_pre_acd.jsonld')
            pre[m]=load(p)
            q=d/f'e2e_{cont}_FullEvidence'/p.name
            assert digest(q)==sources[p.as_posix()]
            sources[q.as_posix()]=digest(q)
        mask=targets(pre['Text'])
        coords=anchors(pre['Text'])
        assert targets(pre['Cascade'])==mask and coords==anchors(pre['Cascade'])
        assert not targets(pre['SAGEE'])
        agreed=None
        for m,g in pre.items():
            assert geometry(g)==geometry(raw) and edges(g)==edges(raw),(cont,name,m)
            before=h(g)
            data[m]=dict(pre=before,eligible=len(targets(g)),initial=len(spaces(g)))
            for mode in ('off','native','dict'):
                branch=copy.deepcopy(g)
                assert h(branch)==before
                if mode=='dict':
                    for sid,node in spaces(branch).items():
                        if sid in mask:node['props:textAnchors']=copy.deepcopy(coords[sid])
                    split=SharedCSS(branch,mask).process()
                    final=TopologyEnricher(GeometryEnricher(split).enrich()).execute_enrichment()
                else:
                    final=GraphEnrichmentPipeline(branch,[],classifier=EnableForTest).run_post_acd(acd_mode='on' if mode=='native' else 'off')
                removed=sorted(set(spaces(g))-set(spaces(final)))
                added=sorted(set(spaces(final))-set(spaces(g)))
                group=spaces(final)
                sig=h([geometry(final),edges(final),{k:labels(group[k])[:1] for k in added}])
                if mode=='off':
                    assert not removed and not added and edges(final)==edges(raw)
                    offsig=sig
                    if m in ['Text','SAGEE']:
                        old=text if m=='Text' else sage
                        original=spaces(old)
                        assert all(labels(n)[:1]==labels(original[k])[:1] for k,n in spaces(final).items()),(name,m)
                elif mode=='native':
                    native=sig
                    if m=='SAGEE':assert sig==offsig
                else:
                    if agreed is None:agreed=sig
                    assert agreed==sig,(cont,name,m,'shared outputs differ')
                    if m in ('Text','Cascade'):assert sig==native
                data[m][mode]=dict(split=len(removed),children=len(added),geometry_edges_children=sig)
                emit(m,mode,final)
            assert h(g)==before
    save(trace,dict(key=prov['drawing_key'],fold=prov['fold'],sources=sources,outputs=outputs,methods=data))
def start():
    ap=argparse.ArgumentParser()
    ap.add_argument('--limit',type=int,default=140)
    ap.add_argument('--jobs',type=int,default=4)
    args=ap.parse_args()
    keys=set(read(B/'common/manifest.json')['benchmark_keys'])
    assert len(keys)==140
    todo=[]
    for c in CONTS:
        sf=B/f'common/e2e_{c}_SAGEE'
        evaluator.validate_sagee_provenance(dict(name=sf.name,dir=str(sf)),str(GT),str(L),('sample',),str(Path.cwd()),Path('data/v3/holdout_gtc'))
        names=sorted(p.stem for p in sf.glob('*.jsonld') if not p.stem.endswith('_raw'))
        assert len(names)==140 and {evaluator.bm.drawing_key(x+'.jsonld') for x in names}==keys
        todo.extend((c,x) for x in names[:args.limit])
    if args.jobs==1:
        for job in todo:run(job)
    else:
        with ProcessPoolExecutor(max_workers=args.jobs) as pool:
            for i,_ in enumerate(pool.map(run,todo),1):
                if i%10==0:print('done',i,flush=True)
if __name__=='__main__':start()
