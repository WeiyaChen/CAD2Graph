"""Describe paired CSS changes and record inference usage from verified artifacts."""
import json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];BASE=ROOT/'output/v3/bench/full_evidence_20261214'
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def spaces(g):return {n['@id']:n for n in g['@graph'] if 'bot:Space' in ([n['@type']] if isinstance(n.get('@type'),str) else n.get('@type',[]))}
out={}
for model in ('DeepSeek-V4-Flash-0731','Qwen3.7-Plus'):
    for condition in ('CDT','VecFloorSeg'):
        folder=BASE/model/condition;m=read(folder/'manifest.json')
        if m['status']!='completed':continue
        s=read(folder/'scores.json');off=s['acd_ablation'][condition+'|FullEvidence'];on=s['e2e_task'][condition+'|FullEvidence']
        def changes(a,b,field):
            d=[b[k][field]-a[k][field] for k in a];return {'improved':sum(v>1e-9 for v in d),'equal':sum(abs(v)<=1e-9 for v in d),'decreased':sum(v< -1e-9 for v in d)}
        count={'initial_spaces':0,'final_spaces':0,'replaced_parents':0,'created_children':0,'drawings_with_splits':0}
        for key in m['completed']:
            pre=spaces(read(folder/'traces'/key/'pre_css.jsonld'));post=spaces(read(folder/f'e2e_{condition}_FullEvidence'/(key+'.jsonld')))
            old=set(pre)-set(post);new=set(post)-set(pre)
            count['initial_spaces']+=len(pre);count['final_spaces']+=len(post);count['replaced_parents']+=len(old);count['created_children']+=len(new);count['drawings_with_splits']+=bool(old)
        out[model+'|'+condition]={'css_geometry_counts':count,'per_drawing_accuracy':changes(off['per_drawing'],on['per_drawing'],'accuracy'),'per_drawing_adjacency_f1':changes(off['topology']['per_drawing'],on['topology']['per_drawing'],'f1'),'off_breakdown':off['breakdown'],'on_breakdown':on['breakdown']}
(BASE/'paired_diagnostics.json').write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps({k:{f:v[f] for f in ('css_geometry_counts','per_drawing_accuracy','per_drawing_adjacency_f1')} for k,v in out.items()},ensure_ascii=False,indent=2))
