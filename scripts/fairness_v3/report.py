"""Render separate tables directly from verified v3 aggregates. Run after audit.py."""
import csv,json,sys,datetime,platform,hashlib,zipfile
from pathlib import Path
from vlm import BASE,MODELS,save,read,sha
from score import table
def load(p):
    with (BASE/p).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def pct(v):return f'{100*float(v):.2f}%' if v!='' else '—'
def delta(a,b):return f"{100*(float(a['accuracy'])-float(b['accuracy'])):.2f}"
def row(*values):return '| '+' | '.join(map(str,values))+' |'
def stats(r):
    return [r['correct']]+[pct(r[k]) for k in ('coverage','accuracy','macro_f1','adjacency_f1')]
NAMES=dict(Text='TextMatching',SAGEE='SAGE-E',Cascade='TextMatching + SAGE-E',Qwen='CAD2KG (Qwen3.7)',Flash='CAD2KG (DS-Flash)')
def css():
    rows=load('css.csv')
    assert len(rows)==30
    out=['# 基线公平性复核与补充实验','',
         '各组均为 140 张标准层图纸、6,383 个参评空间、14 类和 5,992 条无向 GT 邻接边。沿用 v3 的 IoU 0.3、质心回退、首类折叠和多数投票。准确率及覆盖率按全体参评空间计算。各配置各运行一次。','',
         '## 1. 固定切分条件下的分类对照','',
         '分别固定 CDT 与 VecFloorSeg 的初始空间图，复用已有分类及五折 SAGE-E 折外预测。每种方法从同一份分类结果分支。共享 CSS 时，切分对象和文字坐标均来自 TextMatching 字典命中。CSS 使用相同的构件约束、子空间赋类与邻接更新规则。保留未切分空间原有的首类别。逐图核对五种方法的空间 ID、轮廓、邻接与新增子空间首类别。','']
    for c in ['CDT','VecFloorSeg']:
        r={(x['method'],x['css']):x for x in rows if x['front']==c}
        a,b=r['Cascade','off'],r['Cascade','dict']
        out.extend([f'### {c}','',
        f"字典触发的 CSS 实际切分 {b['split']} 个父空间。各方法的覆盖率均从 {pct(a['coverage'])} 变为 {pct(b['coverage'])}，邻接 F1 均从 {pct(a['adjacency_f1'])} 变为 {pct(b['adjacency_f1'])}。",'',
        '| 分类器 | 关闭 CSS 准确率 | 共享 CSS 准确率 | 变化（百分点） | 关闭 CSS Macro-F1 | 共享 CSS Macro-F1 | 共享 CSS 判对数 |',
        '|---|---:|---:|---:|---:|---:|---:|'])
        for m,label in NAMES.items():
            off,on=r[m,'off'],r[m,'dict']
            out.append(row(label,pct(off['accuracy']),pct(on['accuracy']),delta(on,off),pct(off['macro_f1']),pct(on['macro_f1']),on['correct']))
        out+=['',f"共用切分后，Qwen3.7 和 DS-Flash 配置比级联分别多判对 {int(r['Qwen','dict']['correct'])-int(b['correct'])} 和 {int(r['Flash','dict']['correct'])-int(b['correct'])} 个空间，准确率相差 {delta(r['Qwen','dict'],b)} 和 {delta(r['Flash','dict'],b)} 个百分点。",'']
    out+=['## 2. 允许各方法用自身输出触发 CSS','',
      '各方法都经过同一 CSS 程序，触发条件为父空间有至少两个不同的功能类别。SAGE-E 本身只输出单类，因此不会自行触发切分。上表的 SAGE-E 共享 CSS 行额外使用原生文字。TextMatching 与级联使用相同的字典锚点。CAD2KG 完整流程还使用补全的类别和位置。','',
      '| 前端 | 方法 | 切分父空间 | 判对数 | 覆盖率 | 准确率 | Macro-F1 | 邻接 F1 |',
      '|---|---|---:|---:|---:|---:|---:|---:|']
    for x in rows:
        if x['css']=='native':out.append(row(x['front'],NAMES[x['method']],x['split'],*stats(x)))
    out+=['','分类器比较以第一组固定切分为准。第二组同时包含切分候选、坐标和分类决策的差异，用于评价完整流程。相同切分条件下，邻接分数相同，不能据此主张分类器独立改善了邻接。各百分点差值用未取整数据计算。','']
    return out
def vision():
    direct=load('direct.csv')
    out=['## 3. Direct VLM 的模型与提示词对照','',
    '原版 Qwen3.7-Plus 采用历史视口和重试记录。新版两种模型共享同一条改写提示词和同一批 dominant-component-v4 图像。只发送渲染图，要求逐户检查公共核心与小房间、分隔开放功能区，并按门连接或轮廓相交输出邻接。使用 14 个评价类别、0–1000 整数坐标、温度 0 和最多 16,384 个输出词元。两组都请求关闭思考。历史版与新版的视口、类别表、输出格式及重试条件同时变化，无法单独估计提示词的效果。','',
    '| 模型 | 配置 | 有区域图数 | 判对数 | 覆盖率 | 准确率 | Macro-F1 | 邻接 F1 |',
    '|---|---|---:|---:|---:|---:|---:|---:|']
    for r in direct:
        label={'historical':'历史版','enhanced':'新版，共用格式转换','strict':'新版，仅接受坐标对'}[r['setting']]
        out.append(row(r['model'],label,r['nonempty'],*stats(r)))
    out+=['','同一响应经两种解析方式复核。共用格式转换允许单个四元组表示矩形的两个对角点，首尾闭合的连续四元组表示有向线段，混合坐标按点对顺序展开。其他不连贯的全四元组列表丢弃。坐标对分支只接受逐点格式。两者均沿用 v3 的多边形与坐标还原逻辑。达到长度上限的整份响应按空预测计，未按得分选择输出。','']
    for m in MODELS:
        q=load(m+'/responses.csv')
        out.append(f"- [{m} 逐图记录]({m}/responses.csv)包含 {len(q)} 张，{sum(x['finish']=='length' for x in q)} 张达到长度上限，{sum(int(x['n_sys'])==0 for x in q)} 张无有效区域。共转换 {sum(int(x['rectangle']) for x in q):,} 条矩形记录。请求日志中有 {sum(int(x['attempts'])-1 for x in q)} 次接口重试。")
    out+=['','## 4. Direct VLM 结合原生文字与 CSS','',
      '单列混合输入实验。保留每个 VLM 预测的空间和类别，从对应的未标注 CAD 图纸提取原生文字，仅以字典匹配出的多类空间和坐标触发 CSS。无图专家、CAD2KG 类别补全和原生构件。关闭 CSS 时逐项复现各自纯图像分数。','',
      '| 输入版本 | 切分父空间 | 判对数 | 覆盖率 | 准确率 | Macro-F1 | 邻接 F1 |',
      '|---|---:|---:|---:|---:|---:|---:|']
    appendix=[]
    for m in ['historical',*MODELS]:
        path='hybrid/'+m+'/'
        a,b=load(path+'metrics.csv')
        f=load(path+'retained.csv')[0]
        label='Qwen3.7-Plus 历史版' if m=='historical' else m+' 新版'
        out.append(row(label,b['split'],*stats(f)))
        appendix.append(f"- {label}保留 {f['restored']} 条被误删的原有邻接边，邻接 F1 从 {pct(b['adjacency_f1'])} 变为 {pct(f['adjacency_f1'])}。")
    out+=['','CSS 在处理候选空间时可能提前删除邻接引用，切分未成功时部分原有引用没有恢复。上表保留两端 ID 和几何均未变化的原有无向边。仅恢复输入已预测的边，没有用 GT 补边。分类、覆盖和匹配指标与直接执行原程序完全一致。两种向量前端在此检查中均没有丢边。原输出与修复副本均保留。','',*appendix,'']
    return out
def main():
    lines=css()+vision()+['## 5. 比较范围与证据','',
      'R2G 与 DeepFloorplan 继续使用公开权重，仅报告向工程 CAD 渲染图直接迁移的轮廓指标。DeepFloorplan 使用第三方 TF2 复现。CAD2KG 使用原生信息和本数据集训练的折外图专家，方法开发也使用过本基准。不能将这些结果解释为相同监督下的架构排名、微调效果或独立项目的泛化表现。','',
      '独立核对每组逐图覆盖、匹配 IoU、混淆矩阵与邻接 TP、FP、FN。比例在 CSV 中保存为 0–1。可查阅 [CSS 对照](css.csv)、[Direct VLM 对照](direct.csv)、[邻接保留检查](retention.csv)、[输入哈希](sources.json)和[输出清单](manifest.json)。']
    (BASE/'comparison.md').write_text('\n'.join(lines)+'\n','utf8')
    assert len(list((BASE/'verified').glob('*.csv')))==43
    files=[p for p in BASE.rglob('*') if p.is_file() and p.relative_to(BASE).parts[0] not in ['CDT','manifest.json']]
    files+=list(Path('scripts/fairness_v3').glob('*.py'))
    record=dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),python=platform.python_version(),
                hashes={p.as_posix():sha(p.read_bytes()) for p in sorted(files)})
    save(BASE/'manifest.json',record)
    archive=BASE.parent/(BASE.name+'_results.zip')
    with zipfile.ZipFile(archive,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=5) as z:
        for p in [*files,BASE/'manifest.json']:
            if p.suffix!='.jsonld':z.write(p,p.as_posix())
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None
        for name in z.namelist():
            if name in record['hashes']:assert sha(z.read(name))==record['hashes'][name]
        print(len(files),len(z.namelist()),archive.stat().st_size,sha(archive.read_bytes()))
if __name__=='__main__':main()
