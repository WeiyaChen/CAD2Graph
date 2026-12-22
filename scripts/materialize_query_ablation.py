"""Score the saved context-stage prediction, before expert arbitration (no API)."""
import argparse, contextlib, copy, json, subprocess, sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.run_full_evidence_benchmark import read,write,sha,spaces,geometry,adjacency
from src.enricher.semantic_enricher import SemanticEnricher
from src.enricher.geometry_enricher import GeometryEnricher
from src.enricher.enricher_pipeline import GraphEnrichmentPipeline
from src.spatial.domain import SpaceTypePrediction,SOURCE_LLM_INFERENCE

def run(model,condition):
    base=ROOT/'output/v3/bench/full_evidence_20261214'
    source=base/model/condition
    m=read(source/'manifest.json')
    if m['status']!='completed':
        print(model,condition,'pending');return
    out=base/'component_ablation'/model/condition
    name='type_QueryOnly' if condition=='GT' else f'ablation_acd_off_{condition}_QueryOnly'
    mp=out/'manifest.json'
    if mp.exists() and read(mp).get('status')=='completed':return
    out.mkdir(parents=True,exist_ok=True)
    prefix='type_' if condition=='GT' else f'e2e_{condition}_'
    source_hashes={};output_hashes={}
    with (out/'materialization.log').open('w',encoding='utf-8') as log,contextlib.redirect_stdout(log):
        for key in sorted(m['completed']):
            rawpath=ROOT/'output/v3/bench/common'/(prefix+'TextMatching')/(key+'_raw.jsonld')
            auditpath=source/'traces'/key/'pipeline_audit.json'
            raw=read(rawpath);audit=read(auditpath)
            assert set(audit['context_predictions'])==set(spaces(raw))
            assert not any(n.get('props:spaceType') for n in spaces(raw).values())
            predictions=[SpaceTypePrediction(k,v,source=SOURCE_LLM_INFERENCE) for k,v in audit['context_predictions'].items()]
            graph=copy.deepcopy(raw)
            SemanticEnricher(graph,[])._apply_predictions(predictions)
            graph=GeometryEnricher(graph).enrich()
            final=GraphEnrichmentPipeline(graph,[]).run_post_acd(acd_mode='off')
            assert geometry(final)==geometry(raw) and adjacency(final)==adjacency(raw)
            for filename,value in [(key+'.jsonld',final),(key+'_raw.jsonld',raw)]:
                p=out/name/filename;write(p,value);output_hashes[p.relative_to(out).as_posix()]=sha(p)
            for p in (rawpath,auditpath):source_hashes[p.relative_to(ROOT).as_posix()]=sha(p)
    with (out/'evaluation.log').open('w',encoding='utf-8') as log:
        subprocess.run([sys.executable,str(ROOT/'scripts/evaluate_benchmark.py'),'--bench-dir',str(out),'--gt-dir',str(ROOT/'output/v3/gt'),'--label-space-from',str(ROOT/'data/v3/cad2graph_sagee_gtc.labels.json'),'--out-json',str(out/'scores.json')],stdout=log,stderr=subprocess.STDOUT,check=True)
    scores=read(out/'scores.json')
    r=scores['type_task']['QueryOnly'] if condition=='GT' else scores['acd_ablation'][condition+'|QueryOnly']
    assert r['n_drawings']==140 and r['aggregate']['n_gt']==6383
    for rel,h in source_hashes.items():assert sha(ROOT/rel)==h
    write(mp,{'status':'completed','model':model,'condition':condition,'css':'off','n_drawings':140,
              'intervention':'Use exact saved context_predictions before expert arbitration; no resampling, no new API calls.',
              'source_sha256':source_hashes,'output_sha256':output_hashes,'script_sha256':sha(__file__),'scores_sha256':sha(out/'scores.json')})
    print(model,condition,r['aggregate']['accuracy'])

if __name__=='__main__':
    for model in ('DeepSeek-V4-Flash-0731','Qwen3.7-Plus'):
        for condition in ('GT','CDT','VecFloorSeg'):run(model,condition)
