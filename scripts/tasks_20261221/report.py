"""Render the checked CSV without touching the paper build."""
from fixed import OUT
import csv
with (OUT/'summary.csv').open(encoding='utf-8-sig') as f: rows=list(csv.DictReader(f))
def matrix(indices,cols,headers):
    def md(c):return '| '+' | '.join(c)+' |'
    lines=[md(['方法']+headers),md(['---']+['---:']*len(headers))]
    for i in indices:
        row=rows[i]
        assert int(row['id'])==i
        lines.append(md([row['method']]+[f"{float(row[k]):.2%}" if row[k] else '—' for k in cols]))
    return '\n'.join(lines)
def shape(ix):return matrix(ix,['coverage','matched_miou'],['Coverage','Matched mIoU'])
def func(ix):return matrix(ix,['accuracy','macro_f1'],['Accuracy','Macro-F1'])
def edges(ix):return matrix(ix,['adjacency_f1'],['Adjacency F1'])
def graph(ix):return matrix(ix,['coverage','accuracy','macro_f1','adjacency_f1'],['Coverage','Accuracy','Macro-F1','Adjacency F1'])
doc=f"""# CAD2KG 按任务重评

2026-12-21 · 140 张图纸 · 6,383 个标注空间 · 14 类 · 5,992 条无向邻接边

**第 8 轮完整流程识别出 5,222 个标注空间，其中 5,052 个类别正确。邻接 F1 为 31.42%，仍是主要限制。** 以下主表按任务各用一套规则。[全部对照](comparisons.md)包含所有输入和模型配置。

## 1. 空间轮廓恢复

在功能分区前评估候选轮廓。每个预测取 IoU 最大的标注空间，严格大于 0.7 才匹配。Coverage 统计至少被匹配一次的标注空间占比。Matched mIoU 只对通过匹配的预测与标注对求平均，空集记为缺失。它与语义分割的像素级 mIoU 定义不同。

{shape([0,1,2,3,4,5,8,11,14])}

R8 指第 8 轮开发方案。它在功能分区之前已经利用文字及多来源图元。CDT 和 R8 分别覆盖 2,008 和 3,846 个标注空间。R2G 的均值只来自 10 个覆盖空间。DeepFloorplan 有预测但没有通过阈值的匹配，FloorplanVLM 没有形成可评分轮廓。两者均使用第三方复现。Qwen3.7 和 GLM-4.6V 各行均为渲染图直接预测。

## 2. 空间功能识别

固定 CDT 轮廓，关闭切分。分类和图任务统一要求空间 IoU 严格大于 0.5，均关闭质心回退。每个预测匹配至多一个标注空间，按首类别折叠后投票。Accuracy 以全部 6,383 个标注空间为分母，未覆盖或未分类均计错。Macro-F1 对 14 类取等权平均。

{func([15,16,17,18,19,32])}

所有方法使用固定 CDT 时只能匹配 2,218 个空间。R8 固定轮廓版本在每种输入上以同一前端已保存的 DS-Flash 切分前预测作后备，应用 R8 的文字、设备与几何判别，不执行轮廓恢复和分区。在已知标注轮廓上，该组合的准确率为 96.30%，仅用于诊断。固定 VecFloorSeg、GT 及共享切分结果见[全部对照](comparisons.md)。

## 3. 空间邻接恢复

固定 R8 分区后的 7,813 个预测区域和类别，只更换连边算法。原构图器使用已有门预测及轮廓相交，新构图器还使用门扇弧线、门窗、构件和类别等证据。

{edges([59,60])}

邻接命中数由 883 增至 2,012，误报由 1,757 增至 4,803。新构图器召回更多真边，精确率下降。新构图器的 3,583 条误报至少有一个端点未匹配。

## 4. 端到端空间图恢复

各方法使用自身产生的最终空间图。表中的 Coverage 对应功能分区后的空间，匹配按图任务的 IoU > 0.5 执行。前两行使用 CDT，第三行使用第 8 轮完整流程。

{graph([22,23,61])}

R8 的提升涉及轮廓、分类、分区和连边多个环节。单独比较连边算法应看第 3 节。第 8 轮复用了已冻结的 DS-Flash 预测与折外 SAGE-E 结果，未重新训练或调用外部模型。完整流程与各固定输入实验的条件不同。

## 依据与适用范围

- [FloorNet，第 4 节](https://openaccess.thecvf.com/content_ECCV_2018/papers/Chen_Liu_FloorNet_A_Unified_ECCV_2018_paper.pdf#page=8) 对房间检测采用 IoU > 0.7，对关系评价中的房间采用 IoU > 0.5，且同时检查类别和整组门连接。[Raster-to-Graph，第 5.2 节](https://wutomwu.github.io/publications/2024-Raster2Graph/paper.pdf#page=8) 也要求区域预测 IoU > 0.7。
- 本项目借用这两个空间阈值。将 0.5 用于固定轮廓分类是为保持下游任务一致。邻接沿用项目的无向边 F1，端点按几何匹配，类别单独评价。端点未匹配的预测边计误报，映射到同一标注空间的内部边忽略，其余对应相同标注空间对的边去重。以全部图纸汇总的 TP、FP、FN 计算 F1。该指标与 FloorNet 的整组邻居正确率不等价。
- 重评在同一基准上的算法开发及匹配敏感性检查之后完成。第 8 轮参数和预测均已冻结，没有按方法选取不同阈值。结果属于事后统一重评，仍需独立数据检验泛化。旧口径的开发结果保留在原目录，未混入本表。

[全部对照](comparisons.md) · [汇总数据](summary.csv) · [逐图数据](per_drawing.csv) · [复现说明](README.md)
"""
blocks=['# 分任务对照表','每个表使用[重评报告](report.md)对应任务的定义。固定轮廓分区和图恢复的输入条件分组列出。']
for label,fn,idx in [
    ('轮廓恢复',shape,[0,1,2,3,4,5,8,11,14]),
    ('固定 CDT',func,[15,16,17,30,31,18,19,32]),
    ('固定 VecFloorSeg',func,[33,34,35,48,49,36,37,50]),
    ('固定 GT，仅作诊断',func,range(51,59)),
    ('共享字典切分，CDT',func,range(25,30)),
    ('共享字典切分，VecFloorSeg',func,range(43,48)),
    ('固定 R8 节点与类别，替换构图器',edges,[59,60]),
    ('端到端，CDT',graph,range(20,25)),
    ('端到端，VecFloorSeg',graph,range(38,43)),
    ('端到端，仅渲染图',graph,[6,9,12]),
    ('端到端，渲染图与原生文字切分，保留未变化空间的原连接',graph,[7,10,13]),
    ('端到端，开发方案',graph,[61])]:
    blocks.extend(['## '+label,fn(idx)])
blocks.append('固定 GT 组保留项目的几何匹配和全部标注空间分母。3 张图各有一对完全重合的标注轮廓，最大 IoU 并列时取首个，故该组覆盖 6,380 个不同标注空间。不得将本组作为实际图纸恢复结果。')
for f,text in [('report.md',doc),('comparisons.md','\n\n'.join(blocks)+'\n')]:
    file=OUT/f
    if file.exists():assert file.read_text('utf8')==text
    else:file.write_text(text,'utf8')
