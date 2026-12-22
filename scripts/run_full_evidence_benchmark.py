"""Fresh selected-method runs, paired CSS on/off, original v3 evaluation."""
import argparse,copy,datetime,hashlib,json,os,subprocess,sys,time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor,as_completed
from dataclasses import asdict
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
os.environ.setdefault('CAD2GRAPH_CONFIG','src/config/settings_v3.yaml')
os.environ['CAD2GRAPH_BENCH_STRICT']='1'
import httpx
from openai import OpenAI
from src.config.config import settings
from src.enricher.semantic_enricher import SemanticEnricher
from src.enricher.geometry_enricher import GeometryEnricher
from src.enricher.enricher_pipeline import GraphEnrichmentPipeline
from src.io.svg_loader import load_svg
from src.io.svg_parser import parse_svg_texts
from src.spatial.domain import SpaceTypePrediction
from src.spatial.classifiers.full_evidence import FullEvidenceClassifier
from scripts.run_committee_agent import geometry,adjacency,spaces,labels
from scripts import evaluate_benchmark as evaluator

def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,value):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    for attempt in range(30):
        try:
            tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf-8');tmp.replace(p);return
        except PermissionError:
            if attempt==29:raise
            time.sleep(.5)

class FrozenExpert:
    def __init__(self,graph):self.graph=graph
    def classify(self,**inputs):
        assert {c.id for c in inputs['contours']}==set(spaces(self.graph))
        return [SpaceTypePrediction(k,labels(v),source='llm_inference') for k,v in spaces(self.graph).items()]

def run(args):
    common=ROOT/'output/v3/bench/common'
    out=ROOT/'output/v3/bench/full_evidence_20261214'/args.model/args.condition
    prefix='type_' if args.condition=='GT' else f'e2e_{args.condition}_'
    source=common/(prefix+'TextMatching');expert_dir=common/(prefix+'SAGEE')
    files=sorted(source.glob('*_raw.jsonld'));assert len(files)==140
    evaluator.validate_sagee_provenance({'name':expert_dir.name,'dir':str(expert_dir)},str(ROOT/'output/v3/gt'),str(ROOT/'data/v3/cad2graph_sagee_gtc.labels.json'),('sample',),str(ROOT),ROOT/'data/v3/holdout_gtc')
    code=[Path(__file__),*sorted((ROOT/'src/spatial/classifiers').glob('*.py')),
          *sorted((ROOT/'src/enricher').glob('*.py')),ROOT/'scripts/evaluate_benchmark.py',
          ROOT/'src/experiment/bench_metrics.py',ROOT/'src/config/settings_v3.yaml']
    inputs={}
    for p in files:
        key=p.name.removesuffix('_raw.jsonld')
        for q in [p,expert_dir/(key+'.jsonld'),expert_dir/(key+'_provenance.json'),ROOT/'input_data/v3/svg'/(key+'.svg')]:inputs[q.relative_to(ROOT).as_posix()]=sha(q)
    identity={'model':args.model,'condition':args.condition,'method':'FullEvidence','css_branches':['off'] if args.condition=='GT' else ['off','on'],
              'code_sha256':{p.relative_to(ROOT).as_posix():sha(p) for p in code},'source_sha256':inputs,'expert_provenance_verified':True,
              'decoding':{'temperature':.1,'max_tokens':8192,'thinking':'disabled'},'n_drawings':140}
    mp=out/'manifest.json'
    if mp.exists():
        m=read(mp);assert m['identity']==identity,'Changed run identity'
    else:
        m={'identity':identity,'status':'running','completed':{},'errors':{}};write(mp,m)
        for p in code:
            q=out/'code_snapshot'/p.relative_to(ROOT);q.parent.mkdir(parents=True,exist_ok=True);q.write_bytes(p.read_bytes())
    def process(p):
        key=p.name.removesuffix('_raw.jsonld');raw=read(p)
        assert not any(labels(n) for n in spaces(raw).values())
        expert=read(expert_dir/(key+'.jsonld'));assert geometry(raw)==geometry(expert)
        tree,_=load_svg(str(ROOT/'input_data/v3/svg'/(key+'.svg')))
        texts=[{'text':x['text'],'point':x['coords']} for x in parse_svg_texts(tree)]
        engine=SemanticEnricher(raw,texts);trace=out/'traces'/key
        client=OpenAI(api_key=settings.llm_api_key,base_url=settings.llm_base_url,http_client=httpx.Client(trust_env=False),timeout=120,max_retries=2)
        classifier=FullEvidenceClassifier(client=client,model=args.model,sagee_classifier=FrozenExpert(expert))
        try:
            predictions=classifier.classify(contours=engine._build_contours(),texts=engine._build_texts(),components=engine._build_components(),context={'trace_dir':str(trace),'graph':raw})
        finally:client.close()
        pre=copy.deepcopy(raw);SemanticEnricher(pre,texts)._apply_predictions(predictions)
        pre=GeometryEnricher(pre).enrich();write(trace/'predictions.json',[asdict(x) for x in predictions]);write(trace/'pre_css.jsonld',pre)
        hashes={}
        for mode in identity['css_branches']:
            branch=copy.deepcopy(pre)
            final=GraphEnrichmentPipeline(branch,texts,classifier=classifier).run_post_acd(acd_mode=mode)
            if mode=='off':assert geometry(final)==geometry(raw) and adjacency(final)==adjacency(raw)
            name='type_FullEvidence' if args.condition=='GT' else (f'ablation_acd_off_{args.condition}_FullEvidence' if mode=='off' else f'e2e_{args.condition}_FullEvidence')
            for filename,value in [(key+'.jsonld',final),(key+'_raw.jsonld',raw),(key+'_pre_acd.jsonld',pre)]:
                target=out/name/filename;write(target,value);hashes[target.relative_to(out).as_posix()]=sha(target)
        return key,{'output_sha256':hashes,'pre_css_sha256':sha(trace/'pre_css.jsonld')}
    selected=files[:args.limit] if args.limit else files
    pending=[]
    for p in selected:
        key=p.name.removesuffix('_raw.jsonld')
        if key in m['completed']:
            for rel,h in m['completed'][key]['output_sha256'].items():assert sha(out/rel)==h
        else:pending.append(p)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        jobs={pool.submit(process,p):p for p in pending}
        for future in as_completed(jobs):
            key=jobs[future].name.removesuffix('_raw.jsonld')
            try:
                key,result=future.result();m['completed'][key]=result;m['errors'].pop(key,None)
            except Exception as exc:
                m['errors'][key]={'type':type(exc).__name__,'status':getattr(exc,'status_code',None)}
                if isinstance(exc,(ValueError,AssertionError,KeyError)):m['errors'][key]['detail']=str(exc)[:300]
            write(mp,m);print(args.model,args.condition,len(m['completed']),len(m['errors']),flush=True)
    if m['errors']:m['status']='failed';write(mp,m);raise RuntimeError('See manifest errors; no drawings excluded')
    if len(m['completed'])<140:m['status']='smoke_complete';write(mp,m);return
    for rel,h in {**identity['source_sha256'],**identity['code_sha256']}.items():assert sha(ROOT/rel)==h
    with (out/'evaluation.log').open('w',encoding='utf-8') as log:
        subprocess.run([sys.executable,str(ROOT/'scripts/evaluate_benchmark.py'),'--bench-dir',str(out),'--gt-dir',str(ROOT/'output/v3/gt'),'--label-space-from',str(ROOT/'data/v3/cad2graph_sagee_gtc.labels.json'),'--out-json',str(out/'scores.json')],stdout=log,stderr=subprocess.STDOUT,check=True)
    m.update(status='completed',scores_sha256=sha(out/'scores.json'));write(mp,m)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--model',required=True,choices=['DeepSeek-V4-Flash-0731','Qwen3.7-Plus']);p.add_argument('--condition',required=True,choices=['GT','CDT','VecFloorSeg']);p.add_argument('--workers',type=int,default=4);p.add_argument('--limit',type=int,default=0);run(p.parse_args())
