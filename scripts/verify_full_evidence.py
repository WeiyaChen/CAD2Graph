"""Rebuild input evidence and rescore retained full-method predictions offline."""
import collections,contextlib,io,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.run_full_evidence_benchmark import read,write,sha,spaces,labels,geometry,adjacency
from scripts import evaluate_benchmark as ev
from src.enricher.semantic_enricher import SemanticEnricher
from src.io.svg_loader import load_svg
from src.io.svg_parser import parse_svg_texts
from src.spatial.domain import SpaceTypePrediction,SOURCE_LLM_INFERENCE
from src.spatial.classifiers.text_matching import TextMatchingClassifier
from src.spatial.classifiers.committee_agent import prediction_map,first
from src.spatial.classifiers.evidence_tools import EvidenceTools
from src.spatial.sagee.labels import LabelSpace
BASE=ROOT/'output/v3/bench/full_evidence_20261214'

def verify(model,condition):
    folder=BASE/model/condition;m=read(folder/'manifest.json');identity=m['identity']
    if m['status']!='completed':return {'passed':False,'status':'pending'}
    assert len(m['completed'])==140 and not m['errors']
    assert sha(folder/'scores.json')==m['scores_sha256']
    counts=collections.Counter();response_models=collections.Counter();tokens=collections.Counter();trace_hashes={}
    for policy,script in [('protocol_resume.json','resume_full_protocol.py'),('coverage_repair_policy.json','resume_full_query_coverage.py')]:
        if (folder/policy).exists():
            record=read(folder/policy)
            assert record['script_sha256']==sha(ROOT/'scripts'/script)
            counts['resume_policy_hashes_verified']+=1
    for group in ('source_sha256','code_sha256'):
        for rel,h in identity[group].items():
            assert sha(ROOT/rel)==h,rel;counts[group]+=1
            if group=='code_sha256':assert sha(folder/'code_snapshot'/rel)==h
    labelpath=ROOT/'data/v3/cad2graph_sagee_gtc.labels.json';ls=LabelSpace.load(str(labelpath))
    prefix='type_' if condition=='GT' else f'e2e_{condition}_'
    common=ROOT/'output/v3/bench/common';expert=common/(prefix+'SAGEE')
    ev.validate_sagee_provenance({'name':expert.name,'dir':str(expert)},str(ROOT/'output/v3/gt'),str(labelpath),('sample',),str(ROOT),ROOT/'data/v3/holdout_gtc')
    offname='type_FullEvidence' if condition=='GT' else f'ablation_acd_off_{condition}_FullEvidence'
    for key,complete in m['completed'].items():
        for rel,h in complete['output_sha256'].items():assert sha(folder/rel)==h;counts['output_sha256']+=1
        trace=folder/'traces'/key
        assert sha(trace/'pre_css.jsonld')==complete['pre_css_sha256']
        assert sha(folder/offname/(key+'_pre_acd.jsonld'))==complete['pre_css_sha256']
        if condition!='GT':
            assert sha(folder/f'e2e_{condition}_FullEvidence'/(key+'_pre_acd.jsonld'))==complete['pre_css_sha256']
            counts['identical_css_pair_snapshots']+=1
        raw=read(common/(prefix+'TextMatching')/(key+'_raw.jsonld'));off=read(folder/offname/(key+'.jsonld'))
        assert not any(labels(n) for n in spaces(raw).values())
        assert geometry(raw)==geometry(off) and adjacency(raw)==adjacency(off)
        counts['fixed_input_geometry_adjacency']+=1
        tree,_=load_svg(str(ROOT/'input_data/v3/svg'/(key+'.svg')))
        texts=[{'text':x['text'],'point':x['coords']} for x in parse_svg_texts(tree)]
        engine=SemanticEnricher(raw,texts)
        inputs={'contours':engine._build_contours(),'texts':engine._build_texts(),'components':engine._build_components()}
        textpred=TextMatchingClassifier().classify(**inputs)
        locked={p.contour_id for p in textpred if p.types}
        audit=read(trace/'pipeline_audit.json')
        assert locked==set(audit['locked_ids'])
        assert set(audit['context_predictions'])==set(spaces(raw))==set(audit['final_predictions'])
        expertmap={rid:labels(n) for rid,n in spaces(read(expert/(key+'.jsonld'))).items()}
        assert expertmap==audit['expert_predictions']
        targets={rid for rid,v in audit['context_predictions'].items() if rid not in locked and first(v)!=first(expertmap[rid])}
        assert targets==set(audit['disagreement_ids'])
        for rid in set(audit['context_predictions'])-targets:
            assert audit['context_predictions'][rid]==audit['final_predictions'][rid]
        for rid,v in audit['final_predictions'].items():
            assert first(v)==first(labels(spaces(off)[rid]))
        counts['disagreement_rooms']+=len(targets)
        ca=read(trace/'committee_stage/committee_audit.json')
        assert set(ca['targets'])==targets
        counts['committee_fallback_rooms']+=len(ca.get('fallbacks',{}))
        decisions=ca.get('decisions',{})
        for row in decisions.values() if isinstance(decisions,dict) else []:
            counts['committee_decisions']+=1
            counts['committee_decisions_visible_refs']+=bool(row.get('references_present'))
            counts['committee_decisions_unseen_refs']+=bool(row.get('unseen_references'))
        for stage,initial in [('context_stage',textpred),('committee_stage',[SpaceTypePrediction(k,v,source=SOURCE_LLM_INFERENCE) for k,v in audit['context_predictions'].items()])]:
            tools=EvidenceTools(**inputs,initial_predictions=initial);summary=tools.summary()
            if stage=='committee_stage':
                for rid in summary:summary[rid].update(exact_text_locked=rid in locked,graph_expert_candidate=expertmap[rid])
            request=trace/stage/'01_query_request.json'
            if not request.exists():assert stage=='committee_stage' and not targets;continue
            sent=json.loads(read(request)['messages'][1]['content'].split('全图摘要：',1)[1])
            assert sent==summary,(key,stage)
            counts['input_summary_rebuilt']+=1
            p=trace/stage/'02_tool_results.json'
            for row in read(p) if p.exists() else []:
                assert row['result']==tools.query(row['query']['room_ids'],row['query']['kinds'])
                counts['tool_results_rebuilt']+=1
        for p in trace.rglob('*.json'):
            trace_hashes[p.relative_to(folder).as_posix()]=sha(p)
            if p.name.endswith('_request.json'):
                request=read(p)
                assert request['model']==model and request['temperature']==.1 and request['max_tokens']==8192
                assert request['extra_body']['thinking']['type']=='disabled'
                counts['decoding_parameters_verified']+=1
            if p.name.endswith('_response.json'):
                r=read(p);response_models[r.get('model','unreported')]+=1
                for field in ('prompt_tokens','completion_tokens','total_tokens'):tokens[field]+=(r.get('usage') or {}).get(field,0) or 0
                counts['saved_responses']+=1
                counts['schema_extra_repair_responses']+=p.name=='01_query_schema_repair_extra_response.json'
                counts['coverage_extra_repair_responses']+=p.name=='01_query_coverage_repair_extra_response.json'
    score=read(folder/'scores.json');checks=[]
    runs=[(offname,score['type_task']['FullEvidence'] if condition=='GT' else score['acd_ablation'][condition+'|FullEvidence'])]
    if condition!='GT':runs.append((f'e2e_{condition}_FullEvidence',score['e2e_task'][condition+'|FullEvidence']))
    for name,recorded in runs:
        r=ev.evaluate_type({'dir':str(folder/name)},str(ROOT/'output/v3/gt'),sorted(score['gt_paths']),ls,.3)
        assert r['confusion_matrix']==recorded['confusion_matrix']
        assert r['n_drawings']==140 and r['aggregate']['n_gt']==6383
        checks.append(name)
    return {'passed':True,'counts':dict(counts),'confusion_matrix_reproduced':checks,'sagee_folds_revalidated':True,
            'response_models':dict(response_models),'saved_response_usage':dict(tokens),'trace_sha256':trace_hashes,
            'gt_boundary':'Raw geometry (including intentional GT-condition polygons), native SVG text/components and frozen OOF predictions only. Both request summaries and tools reconstructed exactly; reference categories only used by scoring/provenance checks.',
            'citation_boundary':'Reference visibility does not establish semantic support. Empty/unseen references remain audited according to the frozen classifier.',
            'usage_boundary':'Token totals include saved repair responses; interrupted requests with no saved response are not counted.',
            'script_sha256':sha(__file__),'scores_sha256':sha(folder/'scores.json')}

if __name__=='__main__':
    for model in ('DeepSeek-V4-Flash-0731','Qwen3.7-Plus'):
        for condition in ('GT','CDT','VecFloorSeg'):
            dest=BASE/'verification'/model/(condition+'.json')
            if dest.exists() and read(dest).get('passed') and read(dest).get('script_sha256')==sha(__file__):continue
            with contextlib.redirect_stdout(io.StringIO()):result=verify(model,condition)
            if result['passed']:write(dest,result)
            print(model,condition,{k:v for k,v in result.items() if k in ('passed','counts','status')},flush=True)
