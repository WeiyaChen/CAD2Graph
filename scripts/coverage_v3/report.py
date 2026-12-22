"""Summarize the stopped development run and write a project-local audit archive."""
from trial import *
import cv2,platform,zipfile,triangle
def pct(x):
    return '—' if x is None or x=='' else f'{100*float(x):.2f}%'
def row(xs):return '| '+' | '.join(map(str,xs))+' |'
def main():
    a=[read(R/f'trial_{i:02}'/'score.json') for i in range(3)]
    assert [x['stop'] for x in a]==[False,False,True]
    assert not (R/'trial_03').exists()
    work=[dict(round=i,stage=k,**a[i][k]) for i in range(3) for k in ['initial','final']]
    table(R/'results.csv',work)
    doc=['# CAD2KG 空间覆盖率与阈值敏感性','',
    '2026-12-21 · 140 张住宅图纸 · 6,383 个 GT 空间 · 同一基准上的开发实验','',
    '**第 2 轮达到停止条件。** 保留 CDT 与 DS-Flash 的冻结 CSS 输出，加入独立恢复的区域后覆盖 3,879 个空间（60.77%）。在切分前，补入原生图层轮廓后覆盖 3,168 个（49.63%）。请勿将 60.77% 写成初始 CDT 覆盖率、分类准确率或独立测试集成绩。','',
    '## 1. 逐轮结果','',
    '原始协议先取最大 IoU，低于 0.3 时按预测区域的质心回退。Coverage 分母为全部 GT，按覆盖到的不同 GT 计数。匹配 mIoU 只计算匹配对。一对一率要求恰好一项预测匹配一个 GT，且 IoU 至少为 0.5。严格 IoU 列均取消质心回退。','',
    '| 轮次 | 阶段 | 预测数 | 覆盖 GT | Coverage | 匹配 mIoU | 一对一率 | 严格 IoU ≥ 0.5 覆盖率 |',
    '|---|---|---:|---:|---:|---:|---:|---:|']
    for w in work:
        doc.append(row([['原版','第 1 轮','第 2 轮'][w['round']],{'initial':'切分前','final':'切分后'}[w['stage']],w['n_sys'],w['n_covered_gt'],*[pct(w[k]) for k in ['coverage','miou_matched','one_to_one','strict50']]]))
    doc+=['','目标为按 v3 规则至少覆盖 3,830 个空间。最多 20 轮，首次达到即停。原版回放和单因素敏感性测试独立计数。本次第 1 轮增加 506 个，第 2 轮再增加 232 个，总计增加 738 个（11.56 个百分点）。严格 IoU ≥ 0.5 时净增 600 个，一对一匹配净增 587 个。','',
    '## 2. 缺口来源及处理','',
    '40 张图进入 CDT 时没有墙线，其中 21 份实例预测为空列表，另 19 份有实例但没有可用墙线。这 40 张合计包含 1,739 个 GT，原前端没有恢复其中任何空间。由此可知门口封闭和形态阈值只能解决部分问题。实例识别失败的上游原因尚未确定。','',
    '| 冻结输入 | 图纸数 | GT 数 | 原版覆盖数 | 第 1 轮 | 第 2 轮 | 净增 |',
    '|---|---:|---:|---:|---:|---:|---:|',
    '| 无墙线 | 40 | 1,739 | 0 | 506 | 519 | 519 |',
    '| 有墙线 | 100 | 4,644 | 3,141 | 3,141 | 3,360 | 219 |','',
    '1. 第 1 轮仅处理零墙线图纸。从未标注的原始 CAD 转换 SVG 中识别墙、柱、门窗和栏杆等图层，排除面积、房间标注、填充与尺寸图层。20 mm 网格上进行形态学闭运算（名义跨度 160 mm），提取封闭区域，复用原 CDT 的 2 m²、600 mm、250 mm、紧凑度和实心率筛选条件。用原生文字字典识别复合候选，调用项目现有 CSS 切分。其他 100 张保留原始预测。','',
    '2. 第 2 轮对 140 张执行补漏。沿用同一图层规则，用名义跨度 300 mm 的闭运算（20 mm 网格，17×17 核）提取候选。与已有切分前和切分后区域的并集重叠超过自身面积 5% 时拒绝，否则裁去重叠部分并复核形状。新增区域互不重叠。既有轮廓和切分结果不动。这里的闭运算核与 CDT 封口端点距离是不同参数。','',
    '3. 原版图形全部保留。新区域只使用几何与字典文字，未为它们重新运行 SAGE-E、LLM 分类、仲裁或邻接更新。没有训练和额外模型请求。统一评估器复核了 140 张图纸的匹配统计。图层命名和工程图导出习惯会影响适用性，向其他项目迁移尚待验证。','',
    '4. 本实验使用相同 140 张图做迭代和停止判断，未用 GT 作逐图候选选择。补救流程改变了上游输入信息和几何恢复方式。若将它纳入正式端到端对比，需将同一前端交给相关基线，并更新分类和邻接结果。当前论文表格仍对应旧配置。','',
    '## 3. 原始 CDT 阈值敏感性','',
    '固定输入与其余参数，每次只改变一项。默认设置为 2 m²、300 mm、0°。没有将敏感性测试的参数并入停止后的方案。','',
    '| 最小面积 (m²) | 端点距离 (mm) | 角度 (°) | 预测数 | 覆盖数 | Coverage | 匹配 mIoU | 一对一率 |',
    '|---:|---:|---:|---:|---:|---:|---:|---:|']
    for t in read(R/'sensitivity/cdt.json'):
        doc.append(row([t[k] for k in ['min_area_m2','dist_mm','angle_deg','n_sys','n_covered_gt']]+[pct(t[k]) for k in ['coverage','miou_matched','one_to_one']]))
    doc+=['','降低面积下限提高覆盖率，同时引入更多未匹配或重叠不足的区域。0.5 m² 时覆盖率为 42.32%，匹配 mIoU 降至 81.96%。门窗封口端点距离由 300 增至 500 mm 仅多覆盖 12 个空间。角度容差由 0° 增至 15° 多覆盖 71 个空间。','',
    '## 4. 评价匹配规则敏感性','',
    '对相同预测离线评分。v3 含质心回退，其他行仅按指定 IoU 下限匹配。原版两套完整结果可计算分类与邻接，新增几何结果仅报告轮廓。','',
    '| 设置 | 匹配 | Coverage | 匹配 mIoU | Accuracy | Macro-F1 | 邻接 F1 |',
    '|---|---|---:|---:|---:|---:|---:|']
    with (R/'sensitivity/matching.csv').open(encoding='utf-8-sig') as f:
        for z in csv.DictReader(f):
            label={'CDT':'原版初始 CDT','old_flash':'原版 DS-Flash + CSS','old_qwen':'原版 Qwen3.7 + CSS','new_initial':'第 2 轮切分前','new_final':'第 2 轮切分后'}[z['method']]
            doc.append(row([label,z['match']]+[pct(z[k]) for k in ['coverage','matched_miou','accuracy','macro_f1','adjacency_f1']]))
    doc+=['','原版 DS-Flash 的邻接 F1 在取消质心回退后由 39.85% 降至 24.58%（IoU ≥ 0.3），需与匹配协议一并解释。阈值提高会改变进入匹配 mIoU 的区域集合。','',
    '## 5. 材料','',
    '- [逐轮 CSV](results.csv)、[CDT 单因素](sensitivity/cdt.csv)、[匹配规则](sensitivity/matching.csv)中的比例均按 0–1 保存。每轮独立目录保留逐图计数，第 1、2 轮另存几何预测。','- [提示词和字典包](CAD2KG_prompts_dictionary.zip)只包含静态模板、映射、离线填充示例和校验信息。无图纸、真实输入输出、访问凭证。','- [输入输出核验](verification.json)及[运行清单](manifest.json)供内部追溯。报告和几何结果保存在项目内。']
    (R/'report.md').write_text('\n'.join(doc)+'\n','utf8')
    scripts=list(Path('scripts/coverage_v3').glob('*.py'))+[Path('scripts/coverage_v3/supplement.md')]
    extra=[Path(p) for p in ['src/config/settings_v3.yaml','src/spatial/contours/cdt.py','src/spatial/contours/filters.py',
          'src/spatial/classifiers/normalizers.py','src/io/svg_parser.py','src/enricher/acd_processor.py',
          'scripts/evaluate_benchmark.py','src/experiment/bench_metrics.py']]
    files=[p for p in R.rglob('*') if p.is_file() and 'inputs' not in p.parts and p.name!='manifest.json']
    save(R/'manifest.json',dict(python=platform.python_version(),numpy=np.__version__,opencv=cv2.__version__,
        triangle=triangle.__version__,shapely=sh.__version__,elapsed_rounds=2,budget=20,target=.6,
        primary='post-CSS coverage on DS-Flash frozen contours plus additive native layer recovery',stage='development only',
        hashes={p.as_posix():sha(p) for p in files+scripts+extra}))
    dest=B/'CAD2KG_coverage_20261221_internal.zip'
    with zipfile.ZipFile(dest,'x',compression=zipfile.ZIP_DEFLATED) as z:
        for p in files+[R/'manifest.json']+scripts:z.write(p,p.as_posix())
    with zipfile.ZipFile(dest) as z:
        assert z.testzip() is None
        assert all(hashlib.sha256(z.read(p.as_posix())).hexdigest()==sha(p) for p in files+scripts)
        print('archive',len(z.namelist()),dest.stat().st_size,sha(dest))
if __name__=='__main__':main()
