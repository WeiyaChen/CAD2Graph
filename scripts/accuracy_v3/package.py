"""Export the tested results separately from the publication tables."""
from audit import *
import zipfile
def pct(v):return f'{v*100:.2f}%'
def row(xs):return '| '+' | '.join(map(str,xs))+' |'
def build():
    entries=[];drawings=[];overall=[]
    for i in [1,2,3]:
        s=read(path(i)/'scores.json')
        z=read(path(i)/'verified_post.json')
        contours=read(path(i)/'verified_pre.json')['contour']
        tp=z['adjacency']['aggregate']
        pre,post=s['pre'],s['post']
        overall.append(dict(round=i,pre_count=pre['n_sys'],pre_covered=pre['n_covered_gt'],pre_coverage=pre['coverage'],
            pre_miou=pre['miou_matched'],pre_one_to_one=pre['one_to_one'],pre_strict50=pre['strict50'],
            post_count=post['n_sys'],post_covered=post['n_covered_gt'],post_coverage=post['coverage'],
            post_miou=post['miou_matched'],post_one_to_one=post['one_to_one'],post_strict50=post['strict50'],
            **{k:s[k] for k in ('correct','accuracy','conditional','macro_f1','stop')},adjacency_f1=tp['f1']))
        for k,v in sorted(z['function']['per_drawing'].items()):
            b=z['contour']['per_drawing'][k]
            gt=v['n_gt']
            drawings.append(dict(round=i,key=k,n_gt=gt,pre_covered=contours['per_drawing'][k]['n_covered_gt'],
                post_covered=b['n_covered_gt'],correct=round(gt*v['accuracy']),post_regions=b['n_sys'],
                post_miou=b['miou_matched'],accuracy=v['accuracy'],adjacency_f1=z['adjacency']['per_drawing'][k]['f1']))
        assert sum(x['correct'] for x in drawings if x['round']==i)==s['correct']
    for dest,rows in [('summary.csv',overall),('per_drawing.csv',drawings)]:
        if (ROOT/dest).exists():
            assert list(csv.DictReader((ROOT/dest).open(encoding='utf-8-sig')))==[{k:str(v) for k,v in row.items()} for row in rows]
        else:table(ROOT/dest,rows)
    assert [e['stop'] for e in overall]==[False,False,True]
    cls=read(path(3)/'verified_post.json')['function']['confusion_matrix']
    for idx,k in enumerate(L.classes):
        r=cls[idx];v=z['function']['aggregate']
        entries.append(dict(label=k,support=sum(r),correct=r[idx],recall=r[idx]/sum(r),f1=v['f1_by_class'][idx]))
    table(ROOT/'per_class.csv',entries)
    doc=['# CAD2KG 端到端准确率与覆盖率开发实验','',
    '2026-12-21 · 140 张图纸，6,383 个参评空间，14 类，5,992 条无向邻接边。','',
    '**第 3 轮首次同时达标，已停止。** 用户给定端到端准确率和覆盖率目标均为 70%，本轮将覆盖率同时约束在本轮功能切分之前和之后。每项至少 4,469 个，分母为全部 6,383 个空间。最多 20 轮。','',
    '第 3 轮判对 4,880 个，覆盖但未判对 611 个，未覆盖 892 个。覆盖率按去重后的 GT 计，准确率按正确类别数除以全部 GT 计，已覆盖空间条件准确率为 88.87%。端到端准确率不包含邻接是否正确的要求，邻接单独计分。','',
    '## 逐轮结果','',
    '| 轮次 | 切分前覆盖 | 切分后覆盖 | 正确数 | 准确率 | Macro-F1 | 邻接 F1 |',
    '|---|---:|---:|---:|---:|---:|---:|',
    '| 论文原版 CDT + DS-Flash | 38.56% | 49.21% | 2,778 | 43.52% | 52.19% | 39.85% |']
    for s in overall:
        doc.append(row([s['round'],pct(s['pre_coverage']),pct(s['post_coverage']),f"{s['correct']:,}",pct(s['accuracy']),pct(s['macro_f1']),pct(s['adjacency_f1'])]))
    doc+=['','原版行来自 2026-12-14 的冻结结果。新三轮用项目图构建器基于预测门和轮廓相交统一生成邻接，原版使用其已存的 CSS 图。新增实验只复用已存推理与预测构件，不新增模型调用或训练。','',
    '## 几何质量与权衡','',
    '| 轮次 | 前 / 后预测数 | 前 / 后覆盖数 | 前 / 后匹配 mIoU | 前 / 后一对一率 | 前 / 后严格 IoU ≥ 0.5 覆盖率 |',
    '|---|---:|---:|---:|---:|---:|']
    for s in overall:
        def pair(k,formatting=pct):return ' / '.join(formatting(s[stage+'_'+k]) for stage in ['pre','post'])
        doc.append(row([s['round'],pair('count',str),pair('covered',str),pair('miou'),pair('one_to_one'),pair('strict50')]))
    doc+=['','预设目标按原 v3 匹配规则评判。先取最大 IoU，达到 0.3 则匹配，否则按质心包含回退。每个预测最多对应一个 GT，多个预测可对应同一 GT，按首类别多数投票。匹配 mIoU 只对匹配对求均值。一对一率以正好有一项预测匹配且 IoU 至少 0.5 的 GT 占比计。','',
    '第 3 轮覆盖更多空间，切分后匹配 mIoU 从第 2 轮的 77.57% 降至 67.64%，一对一率从 68.68% 略降至 68.62%。切分后共 7,510 个预测区域，6,486 个匹配对，覆盖 5,491 个不同 GT。1,024 个预测未匹配，匹配对数比覆盖数多 995。无超过 1 mm² 的成对区域重叠，仍存在过切分风险。邻接命中 1,475 条，误报 678 条，漏报 4,517 条，F1 低于原论文 DS-Flash 配置。','',
    '## 方案','',
    '1. 第 1 轮固定上一轮图层补漏的几何。保留原 DS-Flash 输出对已有区域的分类，新增区域采用包含的第一条已归一化功能文字，未命中时弃权。','',
    '2. 第 2 轮从未标注 SVG 抽取墙、柱、门窗及栏杆图层，忽略开口层的复杂曲线。30 mm 网格上做约 1 m 的方形闭运算，融合先前的非重叠候选。对存在多个分离文字锚点的区域生成裁剪到父轮廓的 Voronoi 分区。子区域优先按归一化文字赋类，缺失时结合楼梯线、设备、原预测重叠、家具和形态规则。','',
    '3. 第 3 轮将闭运算分为水平和垂直两路后取并集。先用 39 × 1 与 1 × 39 核保留狭窄区域，再以包含曲线的图层通过 13 × 13 核补漏，最后融合前期几何。两个补漏阶段分别排除超过候选自身面积 28% 和 35% 的重叠，裁去其余重叠后复核。最小面积 0.65 m²，保留 250 mm 内缩和形态筛选。功能切分和分类沿用第 2 轮。','',
    '第 2、3 轮的切分前口径是多来源轮廓融合之后、当前文字分区之前，不能记作单独 CDT 成绩。补充候选取自此前图层补漏的切分前文件。其构建时曾同时屏蔽旧版切分前后轮廓，两者并集相对切分前的额外面积逐图小于 1 mm²。判别阶段读取原生文字、已存 DS-Flash 文本归一化、原 DS-Flash 切分后预测及上游构件信息。原 DS-Flash 内含 SAGE-E 折外预测。新分区使用文字锚点 Voronoi 方法，需与原 CSS 区分。','',
    '## 第 3 轮固定预测的匹配敏感性','',
    '| 匹配规则 | 切分后覆盖率 | 端到端准确率 | Macro-F1 | 邻接 F1 |',
    '|---|---:|---:|---:|---:|',
    row(['原 v3 含质心回退']+[pct(s[k]) for k in ['post_coverage','accuracy','macro_f1','adjacency_f1']])]
    for t in csv.DictReader((ROOT/'strict.csv').open(encoding='utf-8-sig')):
        doc.append(row(['仅 IoU ≥ '+t['match']]+[pct(float(t[k])) for k in ['contour_coverage','accuracy','macro_f1','adjacency_f1']]))
    doc+=['','原协议下三项同时达标。若取消质心回退并提高至 IoU 0.5，端到端准确率仍超过 70%，切分前严格覆盖率为 63.18%。不同匹配条件下的性能应分别解释。','',
    '## 核验与使用范围','',
    '- 迭代使用同一基准的汇总表现决定停止。未按图纸使用 GT 选择预测。该结果仅代表同一基准上的开发表现。训练、独立项目泛化和置信区间均不在本次范围内。','- 三轮每轮 140 张。用原项目评估器复核切分前后逐图覆盖数、匹配数、匹配 mIoU、一对一率、分类混淆矩阵和原评分分母。第 3 轮按预测侧字段重放得到相同轮廓和首类。','- 论文原有结果及正式代码不变。新方法改变了前端与功能分区，需要在相同输入条件下安排对照后再决定是否纳入主表。','',
    '[汇总](summary.csv) · [逐图结果](per_drawing.csv) · [类别结果](per_class.csv) · [匹配敏感性](strict.csv) · [原版评估器复核](round_03/verified_post.json) · [复现说明](README.md)']
    (ROOT/'report.md').write_text('\n'.join(doc)+'\n','utf8')
if __name__=='__main__':build()
