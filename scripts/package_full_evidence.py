"""Generate paper-ready data tables from verified scores, without hand-entered results."""
import csv,hashlib,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];BENCH=ROOT/'output/v3/bench';BASE=BENCH/'full_evidence_20261214';OUT=BASE/'paper_tables'
MODELS=('DeepSeek-V4-Flash-0731','Qwen3.7-Plus');SHORT=dict(zip(MODELS,('DeepSeek Flash','Qwen3.7-Plus')))
SOURCES={}
def read(p):
    SOURCES[p.relative_to(ROOT).as_posix()]=hashlib.sha256(p.read_bytes()).hexdigest()
    return json.loads(p.read_text(encoding='utf-8'))
def pct(x):return f'{100*x:.2f}'
def get(score,condition,method,css=False):
    if condition=='GT':return score['type_task'][method]
    return score['e2e_task' if css or 'acd_ablation' not in score or condition+'|'+method not in score.get('acd_ablation',{}) else 'acd_ablation'][condition+'|'+method]
def csvfile(name,rows):
    with (OUT/(name+'.csv')).open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def table(name,headers,rows,caption):
    columns='l'+'r'*(len(headers)-1)
    tex=['% AUTO-GENERATED: scripts/package_full_evidence.py',r'\begin{table}[htbp]',r'\centering',r'\small',r'\caption{'+caption+'}',r'\begin{tabular}{@{}'+columns+r'@{}}',r'\toprule',' & '.join(headers)+r' \\',r'\midrule']
    tex+=[' & '.join(str(x) for x in row)+r' \\' for row in rows]
    tex +=[r'\bottomrule',r'\end{tabular}',r'\end{table}']
    (OUT/(name+'.tex')).write_text('\n'.join(tex)+'\n',encoding='utf-8')
    md=['**'+caption.replace(r'\%','%')+'**','','| '+' | '.join(headers).replace(r'\%','%')+' |','|'+'---|'*len(headers)]
    md+=['| '+' | '.join(str(x).replace(r'$\times$','×').replace(r'$\checkmark$','✓') for x in row)+' |' for row in rows]
    return '\n'.join(md)

def main(*, anchored=False):
    global BASE, OUT
    upstream = BENCH / 'full_evidence_20261214'
    BASE = BENCH / 'anchored_evidence_20261214' if anchored else upstream
    OUT = BASE / 'paper_tables'
    SOURCES.clear()
    summary=read(BASE/'summary.json');assert summary['complete']
    common=read(BENCH/'common/scores.json');cascade=read(upstream/'common/scores.json')
    full={};query={};verified={}
    for model in MODELS:
        for condition in ('GT','CDT','VecFloorSeg'):
            v=read(BASE/'verification'/model/(condition+'.json'));assert v['passed'];verified[model,condition]=v
            full[model,condition]=read(BASE/model/condition/'scores.json')
            m=read(upstream/'component_ablation'/model/condition/'manifest.json');assert m['status']=='completed'
            query[model,condition]=read(upstream/'component_ablation'/model/condition/'scores.json')
    OUT.mkdir(exist_ok=True);sections=[];records=[];perclass=[];errorrows=[]
    for condition in ('CDT','GT','VecFloorSeg'):
        rows=[];sources=[('TextMatching',get(common,condition,'TextMatching')),('SAGE-E',get(common,condition,'SAGEE')),('TextMatching + SAGE-E',get(cascade,condition,'TextSAGEE'))]
        sources +=[(SHORT[m]+' query only',get(query[m,condition],condition,'QueryOnly')) for m in MODELS]
        sources +=[(SHORT[m]+' full',get(full[m,condition],condition,'FullEvidence')) for m in MODELS]
        for name,r in sources:
            a=r['aggregate'];rows.append([name,pct(a['accuracy']),pct(a['macro_f1'])])
            records.append({'condition':condition,'classifier':name,'CSS':'off','accuracy_percent':100*a['accuracy'],'macro_f1_percent':100*a['macro_f1'],'n_drawings':r['n_drawings'],'n_gt':a['n_gt'],'correct':round(a['accuracy']*a['n_gt'])})
            cm=r['confusion_matrix'];classes=common['label_space']['classes'];n=len(classes)
            for i,label in enumerate(classes):
                tp=cm[i][i];support=sum(cm[i]);predicted=sum(cm[j][i] for j in range(n));p=tp/predicted if predicted else 0;q=tp/support if support else 0;f=2*p*q/(p+q) if p+q else 0
                assert abs(f-a['f1_by_class'][i])<1e-9
                perclass.append({'condition':condition,'classifier':name,'class':label,'support':support,'precision_percent':100*p,'recall_percent':100*q,'f1_percent':100*f})
        sections.append(table('classification_'+condition,['Classifier',r'Accuracy (\%)',r'Macro-F1 (\%)'],rows,'Fixed '+condition+' contours with CSS disabled. Query only retains the exact saved predictions before graph-expert arbitration.'))
    cssrows=[];e2erows=[]
    for condition in ('CDT','VecFloorSeg'):
        for name,score,method in [('TextMatching',common,'TextMatching'),('SAGE-E',common,'SAGEE'),('TextMatching + SAGE-E',cascade,'TextSAGEE')]:
            r=get(score,condition,method);e2erows.append([condition,name,r'$\times$',pct(r['aggregate']['accuracy']),pct(r['aggregate']['macro_f1']),pct(r['topology']['aggregate']['f1'])])
        for model in MODELS:
            for enabled in (False,True):
                r=get(full[model,condition],condition,'FullEvidence',enabled);a=r['aggregate'];b=r['breakdown'];t=r['topology']['aggregate']
                cssrows.append([condition+' + '+SHORT[model],r'$\checkmark$' if enabled else r'$\times$',pct(a['accuracy']),pct(b['contour_coverage']),pct(t['f1'])])
                errorrows.append({'condition':condition,'model':model,'CSS':'on' if enabled else 'off','correct':b['n_correct'],'covered_but_wrong':b['n_covered']-b['n_correct'],'uncovered':b['n_uncovered'],'n_gt':b['n_gt'],'accuracy_percent':100*a['accuracy'],'macro_f1_percent':100*a['macro_f1'],'coverage_percent':100*b['contour_coverage'],'conditional_accuracy_percent':100*b['accuracy_given_covered'],'adjacency_f1_percent':100*t['f1']})
                if enabled:e2erows.append([condition,SHORT[model]+' full',r'$\checkmark$',pct(a['accuracy']),pct(a['macro_f1']),pct(t['f1'])])
    direct=read(BENCH/'direct_vlm_repaired/scores.json')['direct_task']['Qwen3.7-Plus']
    e2erows.append(['--','Direct VLM (Qwen3.7-Plus)','--',pct(direct['type']['aggregate']['accuracy']),pct(direct['type']['aggregate']['macro_f1']),pct(direct['topology']['aggregate']['f1'])])
    sections.append(table('end_to_end',['Contour','Classifier','CSS',r'Accuracy (\%)',r'Macro-F1 (\%)',r'Adjacency F1 (\%)'],e2erows,'End-to-end comparison. Baseline and Direct VLM predictions retain their documented v3 protocols; the full-method rows use newly generated predictions.'))
    sections.append(table('css_paired',['Configuration','CSS',r'Accuracy (\%)',r'Coverage (\%)',r'Adjacency F1 (\%)'],cssrows,'Paired CSS comparison. Each disabled/enabled pair shares exactly the same pre-CSS prediction snapshot.'))
    csvfile('classification',records);csvfile('per_class',perclass);csvfile('error_breakdown',errorrows)
    protocol='''# 完整新方法实验交付

所有新方法配置均为单次运行，140 张图、6383 个参评 GT 空间。主分类比较为固定 CDT、CSS 关闭；GT 为辅助分类分析，VecFloorSeg 为另一前端。模型使用 DeepSeek-V4-Flash-0731 和 Qwen3.7-Plus。旧 GLM 结果未改名或混入新方法。

## 数据与协议

- 冻结原 v3 前端输出、原 SVG 文字与构件、原五折 SAGE-E 折外预测；重新执行两种模型的查询、分类和仲裁，生成新预测及下游 CSS 分支。前端、监督基线与 Direct VLM 不因分类器更换而重新训练或重采样。
- 请求温度 0.1、最大输出 8192 tokens、请求 thinking=disabled。采用一次原协议格式修复，异常查询允许有记录的额外工具枚举/目标覆盖修复；这些提示不含 GT 类别或评分。所有原始响应及修复响应保留。具体发生次数见 verification。
- 固定轮廓比较使用完全相同的空间 ID、多边形和邻接；CSS 开关共享同一份 pre-CSS 预测。所有结果沿用原匹配、类别折叠及完整 GT 分母，不排除失败或低分样本。
- Query only 消融直接读取这次运行保存的仲裁前预测；不是另一次模型采样。它衡量加入图模型候选及分歧仲裁的整体作用，不能拆解为单独的图模型或提示词收益。
- 每组已重建请求摘要和工具返回、校验源码及输入输出哈希、重新验证 SAGE-E 折外来源，并从最终 JSON-LD 重现完整分类混淆矩阵。
- 本方法在同一基准上经过自适应开发；本轮为选定配置的重跑，不构成独立测试集泛化验证。证据引用可见性不等于语义支持正确性。

## 输入和输出

每张图输入为未带功能真值的空间多边形、原生文字及位置、构件及位置、原始空间邻接，以及原折外图模型候选。GT 条件有意提供 GT 轮廓，但不提供参考功能类别。

先用文字字典锚定明确命中的类别。模型从全图摘要选择 geometry、nearby_texts、components、neighbors 查询；程序返回真实输入证据后，模型输出空间 ID、类别列表、状态和证据 ID。再对未锁定且与图模型首类别不一致的空间查询并仲裁。最终分类保留类别顺序及相符原生文字锚点。CSS 根据这些多类别预测和锚点执行既有切分，再更新下游图属性。

## 用于论文的文件

本目录提供完整 LaTeX 三线表、分类/逐类 P-R-F1/误差分解 CSV，以及全部数字来源哈希。新表尚未替换论文正文中的旧表和旧图；写作时应统一采用这里的新配置，旧 weak/enriched 消融不能改名为新方法组件消融。原轮廓比较与 Direct VLM 可沿用其存档协议。完整请求、响应、最终预测在本目录上一级对应模型目录。
'''
    if anchored:
        protocol = """# 正式方法：证据仲裁与文字锚点补全

固定 v3 的 140 张图、6,383 个参评 GT，原匹配、类别折叠与五折 SAGE-E。CDT 是主要分类比较，GT 是辅助比较，VecFloorSeg 为另一恢复前端。固定分类均关闭 CSS。当前版本对应 AnchorCompletedClassifier，内部 FullEvidence 键由本目录的 manifest 定义。

- 继承 full_evidence_20261214 中同模型、同前端的查询、仲裁和原始折外候选，冻结后仅追加类别与原生位置。原对照方法、Direct VLM 和仲裁前预测无变化；CSS-on 未补全行取相应上游结果。
- Flash 与 Qwen 分别在线归一化每张图字典未命中的去重原文。不发送 GT 或历史映射，不跨模型共享。每模型 131 张图有请求、9 张无需请求。温度 0.1，上限 8192 tokens，请求 thinking=disabled。各模型的同图结果供三个轮廓条件复用。
- 补全只使用标准类别及轮廓内的真实插入点。保留原首类；首类有位置支持才允许补入其他位置的功能，排除同点冲突。只补类别对照保留已有坐标，不追加新坐标。CSS 开关使用完全相同的补全后预测。
- 新方法十组主结果及四组仅补类别对照重新评分。关闭 CSS 后，逐图分类指标与混淆矩阵与上游完全相同。每组重新校验原五折来源及图谱输出哈希。原始请求和响应位于上一级各模型 normalization 目录；上游查询及仲裁轨迹在原实验目录。
- 同一基准上的自适应开发与配对实验，未独立检验跨数据泛化。当前表为写作输入，未覆盖稿件中的历史表。
"""
    (OUT/'README.md').write_text(protocol+'\n\n'+'\n\n'.join(sections)+'\n',encoding='utf-8')
    (OUT/'sources.json').write_text(json.dumps({'source_sha256':SOURCES,'generator_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()},ensure_ascii=False,indent=2),encoding='utf-8')
    print('Packaged',len(records),'classification rows,',len(perclass),'per-class rows,',len(errorrows),'CSS rows')

if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--anchored',action='store_true')
    main(anchored=parser.parse_args().anchored)
