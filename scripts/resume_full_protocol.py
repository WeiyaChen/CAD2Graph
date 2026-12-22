"""Resume protocol failures with one explicit additional tool-schema repair.

Original responses are retained. No classification score or GT is available to
this repair; it only restates the four permitted tool names.
"""
import argparse,hashlib,json,sys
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
            extra=messages+[{'role':'assistant','content':raw},{'role':'user','content':'工具名称仍不合法。kinds只能是geometry、nearby_texts、components、neighbors之一；contained_texts是摘要字段而非工具，需要查询文字时用nearby_texts。只修复查询JSON，保留要查询的空间，不作分类。'}]
            result,raw=original(self,extra,trace_dir,'01_query_schema_repair_extra')
    return result,raw

EvidenceReviewAgent._ask=ask
p=argparse.ArgumentParser();p.add_argument('--model',required=True);p.add_argument('--condition',required=True);p.add_argument('--workers',type=int,default=4);p.add_argument('--limit',type=int,default=0);args=p.parse_args()
out=ROOT/'output/v3/bench/full_evidence_20261214'/args.model/args.condition
runner.write(out/'protocol_resume.json',{'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'policy':'One extra query tool-enum repair, original responses retained; no GT or scores used.'})
runner.run(args)
