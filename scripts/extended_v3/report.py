"""Produce a separate comparison and reproducibility manifest; leave existing paper tables intact."""
import csv,datetime,hashlib,json,platform
from pathlib import Path
from extract import BASE
from score import digest,save
def read(p): return json.loads(p.read_text("utf8"))
def pct(x): return '—' if x is None else f'{100*x:.2f}%'
def report():
    common=BASE.parent/'common/scores.json'
    direct=BASE.parent/'direct_vlm_repaired/scores.json'
    existing=BASE.parent/'anchored_evidence_20261214/paper_tables/error_breakdown.csv'
    methods={'r2g':'R2G','dfp':'DeepFloorplan (TF2)','vlm':'FloorplanVLM (GRPO)'}
    rows=[]
    for method,label in methods.items():
        z=read(BASE/(method+'_scores.json'))
        s=z['summary']
        assert len(z['diagnostics'])==140
        rows.append(dict(model=label,stage='raster transfer',nonempty=s['nonempty'],regions=s['n_sys'],
                         covered=s['n_covered_gt'],pairs=s['n_matched'],coverage=s['coverage'],
                         matched_miou=s['miou_matched'] if s['n_matched'] else None,
                         correct=s['correct'],accuracy=s['accuracy'],macro_f1=s['macro_f1'],
                         adjacency_f1=(s['adjacency'] or {}).get('f1')))
    from shapely import wkt
    area=[wkt.loads(n['geo:asWKT']).area/1e6 for f in (BASE/'dfp_graphs').glob('*.jsonld') for n in read(f)['@graph']]
    assert len(area)==rows[1]['regions']
    tiny=sum(v<0.1 for v in area)
    diags=read(BASE/'vlm_scores.json')['diagnostics'].values()
    def total(k): return sum(v.get(k,0) for v in diags)
    capped=sum(v['tokens']==4096 for v in diags)
    assert all((v['tokens']==4096) != v['valid_json'] for v in diags)
    assert total('raw_rooms')==total('bad_refs')+total('open')+total('valid')
    assert rows[2]['regions']==0 and list(read(BASE/'dfp_scores.json')['summary']['labels'])==['living_kitchen_dining']
    for row in rows[1:3]:
        row.update(correct=None,accuracy=None,macro_f1=None)
    d=read(direct)['direct_task']['Qwen3.7-Plus']
    c=d['contour']['aggregate']
    a=d['type']['aggregate']
    rows.append(dict(model='Direct VLM (Qwen3.7)',stage='direct, historical renders',nonempty=sum(v['n_sys']>0 for v in d['contour']['per_drawing'].values()),
                     regions=c['n_sys'],covered=c['n_covered_gt'],pairs=c['n_matched'],coverage=c['coverage'],
                     matched_miou=c['miou_matched'],correct=round(a['accuracy']*6383),accuracy=a['accuracy'],
                     macro_f1=a['macro_f1'],adjacency_f1=d['topology']['aggregate']['f1']))
    for name in ['CDT','VecFloorSeg']:
        z=read(common)['contour_task'][name]
        c=z['aggregate']
        rows.append(dict(model=name,stage='initial contours',nonempty=sum(v['n_sys']>0 for v in z['per_drawing'].values()),
                         regions=c['n_sys'],covered=c['n_covered_gt'],pairs=c['n_matched'],coverage=c['coverage'],
                         matched_miou=c['miou_matched'],correct=None,accuracy=None,macro_f1=None,adjacency_f1=None))
    for r in csv.DictReader(existing.open(encoding='utf-8-sig')):
        if r['CSS']!='on': continue
        name='DS-Flash' if r['model'].startswith('DeepSeek') else 'Qwen3.7'
        rows.append(dict(model=r['condition']+' + CAD2KG ('+name+')',stage='CSS on',nonempty=None,regions=None,
                         covered=6383-int(r['uncovered']),pairs=None,coverage=float(r['coverage_percent'])/100,
                         matched_miou=None,correct=int(r['correct']),accuracy=float(r['accuracy_percent'])/100,
                         macro_f1=float(r['macro_f1_percent'])/100,adjacency_f1=float(r['adjacency_f1_percent'])/100))
    for r in rows:
        assert abs(r['coverage']*6383-r['covered'])<1e-6
        if r['accuracy']!=None: assert abs(r['accuracy']*6383-r['correct'])<1e-6
    with (BASE/'comparison.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    lines=['# CAD2KG 补充基线对照','',
           '每个新增模型均使用 140 张无标注的 CAD 渲染图。覆盖率和准确率的分母均为 6,383 个 GT 空间。无输出图保留在分母中，匹配 mIoU 仅针对匹配对。','',
           '## 新增基线与已有直接预测','',
           '| 方法 | 有区域的图 | 预测区域 | 覆盖 GT | 匹配对 | 覆盖率 | 匹配 mIoU | 判对 | 准确率 | Macro-F1 | 邻接 F1 |',
           '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for r in rows[:4]:
        lines.append('| '+' | '.join('—' if v is None else str(v) for v in [r['model'],r['nonempty'],r['regions'],r['covered'],r['pairs'],pct(r['coverage']),pct(r['matched_miou']),r['correct'],pct(r['accuracy']),pct(r['macro_f1']),pct(r['adjacency_f1'])])+' |')
    lines+=['','## 如何解读这三组结果','',
        f"- R2G 的匹配 mIoU 只涉及 {rows[0]['pairs']} 对。邻接分数来自预测区域相交得到的边，详见[逐图统计](r2g_per_drawing.csv)。",
        f"- DeepFloorplan 有 {tiny:,} 个区域小于 0.1 m²。多个碎片可以经质心回退匹配同一 GT，匹配对数与覆盖空间数不同。后处理只保留了客厅、厨房、餐厅合并类别，无法唯一对应本项目类别。详见[逐图统计](dfp_per_drawing.csv)。",
        f"- FloorplanVLM 采用贪心解码，{capped}/140 张达到 4,096 个生成词元上限且无法解析完整结构。其余 {total('valid_json')} 张共 {total('raw_rooms')} 条房间记录，{total('bad_refs')} 条墙段引用无效或不足，{total('open')} 条无法确定唯一闭环。没有匹配对，匹配 mIoU 无定义。详见[诊断](vlm_scores.json)。",
        '- DeepFloorplan 和 FloorplanVLM 按全量惩罚口径均为 0 个判对，准确率和 Macro-F1 均为 0%。前者缺少可对应的类别，后者没有有效区域，表中不列为独立分类比较。CSV 中比例按 0–1 保存，空值同表中横线。',
        '', '## 原有轮廓与完整流程','',
            '| 方法 | 阶段 | 覆盖率 | 匹配 mIoU | 准确率 | Macro-F1 | 邻接 F1 |','|---|---|---:|---:|---:|---:|---:|']
    for r in rows[4:]:
        lines.append('| '+' | '.join([r['model'],r['stage']]+[pct(r[k]) for k in ['coverage','matched_miou','accuracy','macro_f1','adjacency_f1']])+' |')
    lines+=['','## 解释与来源','',
      '- 新增三组采用相同的 dominant-component-v4 视口，不提供 GT。R2G 按作者 demo 缩放到 512 并居中补白，TF2 复现按实现缩放至 512 × 512，GRPO 模型采用长边 1024 的输出坐标。保留原 Direct VLM 的历史混合视口及重试设置。',
      '- [R2G](https://github.com/SizheHu/Raster-to-Graph) 使用官方 checkpoint0299。只对恢复的房间区域按几何相交派生无向边。墙图的墙段不计为房间邻接。',
      '- [DeepFloorplan 第三方 TF2 复现](https://github.com/zcemycl/TF2DeepFloorplan) 使用该仓库提供的 SavedModel。R3D 的客厅、厨房、餐厅合并标签不拆分猜测。墙体和开口分割没有区分门窗，分离的区域掩膜无法可靠推导邻接，故不报告该项。',
      '- [FloorplanVLM 第三方复现](https://huggingface.co/mudasir13cs/qwen25-vl-3b-floorplan-grpo) 使用 Qwen2.5-VL-3B-Instruct 和 CubiCasa5K 上训练的 GRPO 适配器。仅从合法 JSON 中按房间引用的墙段恢复唯一闭环，未引用有效墙段、开环及截断单独记账。',
      '- 模型原生标签按固定字典映射，无法对应的类别保留为类别外预测并计错。类别覆盖差异会影响准确率。无可用的对应项用横线表示。新增结果反映公开模型直接迁移到本批 CAD 渲染图的表现。CAD2KG 使用本项目五折监督图专家和原生 CAD 信息。',
      '- 本次没有训练模型，未新增 GraphSAGE 或邻接规则对照。原 CSS 配对消融沿用。逐图记录见同目录各方法的 per_drawing.csv、scores.json、manifest_local.json 和原始预测包。']
    (BASE/'comparison.md').write_text('\n'.join(lines)+'\n','utf8')
    src=[common,direct,existing,*Path('scripts/extended_v3').glob('*.py'),
         *BASE.glob('*.zip'),*BASE.glob('*.csv'),*BASE.glob('*.json'),*BASE.glob('*.md'),
         *BASE.glob('*.log'),*BASE.glob('source_snapshot/*.py'),BASE/'assets/checkpoint0299.pth',BASE/'assets/dfp_model.zip']
    record=dict(generated=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        python=platform.python_version(),hashes={str(p):digest(p) for p in src if p.name!='run_manifest.json'},
        source_commits=dict(R2G="04f14b36a26ccc0986d300243f64db8f388dd6ef",TF2DeepFloorplan="b5860f2976cbb77100c4e7f6b1318a2ac3e4a818",
                            Qwen=read(BASE/'assets/qwen.json')['sha'],GRPO=read(BASE/'assets/grpo.json')['sha']))
    save(BASE/'run_manifest.json',record)
if __name__=='__main__': report()
