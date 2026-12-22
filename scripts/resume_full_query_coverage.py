"""One bounded schema repair for omitted mandatory query targets, no GT input."""
import argparse,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts import run_full_evidence_benchmark as runner
from src.spatial.classifiers.evidence_agent import EvidenceReviewAgent
original=EvidenceReviewAgent._ask

def ask(self,messages,trace_dir,stage):
    result,raw=original(self,messages,trace_dir,stage)
    if stage=='01_query_repair':
        queries=result.get('queries')
        valid=isinstance(queries,list) and all(isinstance(q,dict) and isinstance(q.get('kinds'),list) and bool(q['kinds']) and all(k in ('geometry','nearby_texts','components','neighbors') for k in q['kinds']) for q in queries)
        if not valid:
            result,raw=original(self,messages+[{'role':'assistant','content':raw},{'role':'user','content':'工具名称仍不合法。kinds只能是geometry、nearby_texts、components、neighbors之一；contained_texts是摘要字段而非工具，需要查询文字时用nearby_texts。只修复查询JSON，保留要查询的空间，不作分类。'}],trace_dir,'01_query_schema_repair_extra')
        if Path(trace_dir).name=='context_stage':
            summary=json.loads(messages[1]['content'].split('全图摘要：',1)[1])
            required={rid for rid,row in summary.items() if not any(p['types'] for p in row['initial_predictions'])}
            queries=result.get('queries',[])
            queried={rid for q in queries if isinstance(q,dict) for rid in q.get('room_ids',[]) if isinstance(rid,str)} if isinstance(queries,list) else set()
            missing=required-queried
            if missing:
                extra=messages+[{'role':'assistant','content':raw},{'role':'user','content':'查询计划仍遗漏必须查询的无标签空间：'+json.dumps(sorted(missing))+'。请输出完整queries，保留已有查询并补齐遗漏。可以将多个room_ids合并为一次查询，kinds只能是geometry、nearby_texts、components、neighbors。只输出查询JSON，不分类。'}]
                result,raw=original(self,extra,trace_dir,'01_query_coverage_repair_extra')
    return result,raw

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--model',required=True);p.add_argument('--condition',required=True);p.add_argument('--workers',type=int,default=8);p.add_argument('--limit',type=int,default=0);p.add_argument('--prepare-only',action='store_true');args=p.parse_args()
    EvidenceReviewAgent._ask=ask
    out=ROOT/'output/v3/bench/full_evidence_20261214'/args.model/args.condition
    runner.write(out/'coverage_repair_policy.json',{'script_sha256':runner.sha(__file__),'policy':'One extra query coverage repair, only when mandatory unlabelled IDs remain absent after the ordinary repair. Original outputs retained; no GT or scores supplied.'})
    if args.prepare_only:
        from openai import OpenAI
        import httpx
        from src.config.config import settings
        with OpenAI(api_key=settings.llm_api_key,base_url=settings.llm_base_url,http_client=httpx.Client(trust_env=False),timeout=120,max_retries=2) as client:
            agent=EvidenceReviewAgent(client=client,model=args.model)
            for key,error in runner.read(out/'manifest.json')['errors'].items():
                if 'unlabelled rooms must be queried' in error.get('detail',''):
                    trace=out/'traces'/key/'context_stage'
                    request=runner.read(trace/'01_query_repair_request.json')
                    ask(agent,request['messages'],trace,'01_query_repair')
                    print('Prepared query repair',key,flush=True)
    else:runner.run(args)
