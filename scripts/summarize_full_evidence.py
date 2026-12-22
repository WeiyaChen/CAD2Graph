"""Report only completed full-evidence runs from their original scores."""
from pathlib import Path
import json,hashlib
ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'output/v3/bench/full_evidence_20261214'
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
rows=[];states=[]
for model in ('DeepSeek-V4-Flash-0731','Qwen3.7-Plus'):
    for condition in ('GT','CDT','VecFloorSeg'):
        folder=BASE/model/condition;mp=folder/'manifest.json'
        if not mp.exists():states.append({'model':model,'condition':condition,'status':'not_started'});continue
        m=read(mp);state={'model':model,'condition':condition,'status':m['status'],'completed':len(m['completed']),'errors':len(m['errors'])};states.append(state)
        if m['status']!='completed':continue
        score=folder/'scores.json';assert sha(score)==m['scores_sha256'];s=read(score)
        entries=[('off',s['type_task']['FullEvidence'])] if condition=='GT' else [('off',s['acd_ablation'][condition+'|FullEvidence']),('on',s['e2e_task'][condition+'|FullEvidence'])]
        for css,r in entries:
            assert r['n_drawings']==140 and r['aggregate']['n_gt']==6383
            a=r['aggregate'];rows.append({'model':model,'contour':condition,'CSS':css,'accuracy':a['accuracy'],'macro_f1':a['macro_f1'],'coverage':r.get('breakdown',{}).get('contour_coverage'),'adjacency_f1':r.get('topology',{}).get('aggregate',{}).get('f1'),'score_sha256':sha(score)})
lines=['# 新方法完整实验','', '固定 v3 140 张图，6383 个参评 GT 空间。GT 分类关闭 CSS；恢复轮廓的开关分支共享同一份分类快照。','', '| Model | Contour | CSS | Accuracy (%) | Macro-F1 (%) | Coverage (%) | Adjacency F1 (%) |','|---|---|---|---:|---:|---:|---:|']
for r in rows:
    fmt=lambda x:'—' if x is None else f'{100*x:.2f}'
    lines.append('| '+' | '.join([r['model'],r['contour'],r['CSS'],*[fmt(r[k]) for k in ('accuracy','macro_f1','coverage','adjacency_f1')]])+' |')
lines+=['','## 运行状态','']+[f'- {s["model"]} / {s["condition"]}: {s["status"]}，完成 {s.get("completed",0)}/140，失败 {s.get("errors",0)}。' for s in states]
complete=len(rows)==10 and all(x['status']=='completed' for x in states)
(BASE/'results.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
(BASE/'summary.json').write_text(json.dumps({'complete':complete,'rows':rows,'states':states},ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps({'complete':complete,'states':states},ensure_ascii=False))
