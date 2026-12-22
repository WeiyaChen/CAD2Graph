"""Resolve disagreements with an out-of-fold graph expert using input evidence."""
import json
from pathlib import Path

from .evidence_agent import EvidenceReviewAgent, LABELS
from .evidence_tools import EvidenceTools
from .evidence_agent_v2 import SYSTEM_V2

FOLD = {'SunRoom':'Balcony', 'PublicCorridor':'Corridor', 'MainCorridor':'Corridor',
        'SecondaryCorridor':'Corridor', 'WaterRoom':'EquipmentRoom',
        'ElectricalRoom':'EquipmentRoom','VentilationRoom':'EquipmentRoom'}


def first(values):
    return FOLD.get(values[0], values[0]) if values else 'Unknown'


def prediction_map(contours, predictions):
    result = {c.id: [] for c in contours}
    for p in predictions:
        if p.contour_id not in result: raise ValueError('Unknown prediction ID')
        result[p.contour_id].extend(x for x in p.types if x not in result[p.contour_id])
    return result


class CommitteeEvidenceAgent(EvidenceReviewAgent):
    def review(self, *, contours, texts, components, initial_predictions,
               expert_predictions, locked_ids, trace_dir):
        initial = prediction_map(contours,initial_predictions)
        expert = prediction_map(contours,expert_predictions)
        target = {rid for rid in initial if rid not in locked_ids and first(initial[rid]) != first(expert[rid])}
        tools = EvidenceTools(contours,texts,components,initial_predictions=initial_predictions)
        summary = tools.summary()
        for rid in summary:
            summary[rid]['exact_text_locked'] = rid in locked_ids
            summary[rid]['graph_expert_candidate'] = expert[rid]
        path=Path(trace_dir);path.mkdir(parents=True,exist_ok=True)
        if not target:
            (path/'committee_audit.json').write_text(json.dumps({'targets':[],'decisions':[]}),encoding='utf-8')
            return initial
        system = SYSTEM_V2 + '''
本轮你是两个分类器的仲裁者。initial_predictions来自文字与空间证据推断；graph_expert_candidate来自独立监督图模型的折外预测。
两者都是候选而非事实。不能因第一个是语言模型输出而优先选择它。
监督模型擅长从整体空间分布和拓扑识别局部证据稀少的类别，但合并或畸形轮廓可能超出它的经验。
语言模型可能误把普通家具或附近不属于本房间的文字当作功能证据。
使用明确室内文字、真正属于室内的诊断性构件、形状与邻接相互核查。
如果局部证据无法区分两个候选，优先采用图模型的统计判断；如果与明确的本地证据矛盾则拒绝该候选。
exact_text_locked空间禁止改动。本轮只裁决明确列出的分歧空间。'''
        prompt='''请为每个分歧空间选择能区分两个候选的证据查询。可用geometry/nearby_texts/components/neighbors。
输出 {"queries":[{"room_ids":["ID"],"kinds":["geometry","components"]}]}，每个分歧目标至少查询一次，可查询其邻居作为补充。
不要输出分析过程。分歧目标：'''+json.dumps(sorted(target))+'\n全图摘要：'+json.dumps(summary,ensure_ascii=False)
        messages=[{'role':'system','content':system},{'role':'user','content':prompt}]
        def query_valid(answer):
            qs=answer.get('queries');seen=set()
            if not isinstance(qs,list):raise ValueError('queries list required')
            for q in qs:
                if not isinstance(q,dict):raise ValueError('query object required')
                ids,kinds=q.get('room_ids'),q.get('kinds')
                if not isinstance(ids,list) or not ids or any(not isinstance(x,str) or x not in initial for x in ids):raise ValueError('invalid query IDs')
                if not isinstance(kinds,list) or not kinds or any(x not in EvidenceTools.KINDS for x in kinds):raise ValueError('invalid query kinds')
                seen.update(ids)
            if not target<=seen:raise ValueError('missing query targets '+str(sorted(target-seen)))
            return qs
        audit={'targets':sorted(target),'decisions':{},'fallbacks':{}}
        try:
            plan,raw=self._ask(messages,path,'01_query')
            try:queries=query_valid(plan)
            except ValueError as exc:
                plan,raw=self._ask(messages+[{'role':'assistant','content':raw},{'role':'user','content':str(exc)+'。修正完整JSON。'}],path,'01_query_repair')
                queries=query_valid(plan)
            outputs=[{'query':q,'result':tools.query(q['room_ids'],q['kinds'])} for q in queries]
            (path/'02_tool_results.json').write_text(json.dumps(outputs,ensure_ascii=False,indent=2),encoding='utf-8')
            messages += [{'role':'assistant','content':raw},{'role':'user','content':'工具返回：'+json.dumps(outputs,ensure_ascii=False)+'''
现在逐一裁决所有分歧目标。选最有证据支持的类别，两个候选都不合适时也可选允许类别中的另一项。
输出 {"decisions":{"空间ID":{"types":["类别"],"evidence_ids":["真实ID"],"status":"supported|insufficient_evidence|suspected_merge"}}}。
所有分歧目标必须恰好出现一次。只输出决定，不输出推理过程。证据不足允许空引用，不得虚构证据ID。'''}]
            answer,raw=self._ask(messages,path,'03_decide')
            def validate(answer):
                ds=answer.get('decisions')
                if not isinstance(ds,dict) or set(ds)!=target:raise ValueError('decisions must cover exactly target IDs')
                for rid,row in ds.items():
                    if not isinstance(row,dict) or not isinstance(row.get('types'),list) or not row['types'] or any(v not in LABELS for v in row['types']):raise ValueError('invalid categories for '+rid)
                return ds
            try:decisions=validate(answer)
            except ValueError as exc:
                answer,_=self._ask(messages+[{'role':'assistant','content':raw},{'role':'user','content':str(exc)+'。修正完整decisions对象，合法目标：'+json.dumps(sorted(target))}],path,'03_decide_repair')
                decisions=validate(answer)
            def collect(value):
                result=set()
                if isinstance(value,dict):
                    if isinstance(value.get('evidence_id'),str):result.add(value['evidence_id'])
                    result.update(value.get('door_evidence_ids',[]))
                    for v in value.values():result.update(collect(v))
                elif isinstance(value,list):
                    for v in value:result.update(collect(v))
                return result
            visible=collect(summary)|collect(outputs)|set(summary)
            result={k:list(v) for k,v in initial.items()}
            for rid,row in decisions.items():
                result[rid]=list(dict.fromkeys(row['types']))
                refs=row.get('evidence_ids',[])
                refs=refs if isinstance(refs,list) and all(isinstance(x,str) for x in refs) else []
                audit['decisions'][rid]={**row,'unseen_references':sorted(set(refs)-visible),
                                          'references_present':bool(refs) and set(refs)<=visible}
            return result
        except (ValueError,TypeError,KeyError) as exc:
            # Explicit robust fallback uses the existing model prediction, never GT.
            audit['fallbacks']={rid:type(exc).__name__+': '+str(exc)[:300] for rid in target}
            return initial
        finally:
            (path/'committee_audit.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2),encoding='utf-8')
