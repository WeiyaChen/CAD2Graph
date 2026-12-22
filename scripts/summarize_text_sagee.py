"""Generate comparison tables from the verified TextSAGEE and frozen v3 scores."""
from pathlib import Path
import csv
import hashlib
import json

ROOT = Path(__file__).resolve().parents[1]
BENCH = ROOT / 'output/v3/bench'
OUT = BENCH / 'text_sagee'


def load(path):
    return json.loads(path.read_text(encoding='utf-8'))


def main():
    paths = {name: BENCH / name / 'scores.json' for name in (
        'common', 'DeepSeek-V4-Flash-0731', 'GLM-5.3', 'text_sagee')}
    sources = {name: load(path) for name, path in paths.items()}
    verification = load(OUT / 'inference_verification.json')
    manifest = load(OUT / 'manifest.json')
    assert verification['passed'] and manifest['status'] == 'completed'
    assert hashlib.sha256(paths['text_sagee'].read_bytes()).hexdigest() == manifest['scores_sha256']
    common, hybrid = sources['common'], sources['text_sagee']
    ds, glm = sources['DeepSeek-V4-Flash-0731'], sources['GLM-5.3']
    groups = {
        'GT input, historical mixed CSS settings (auxiliary; controlled LLM rerun pending)': [
            ('TextMatching', common['type_task']['TextMatching']),
            ('SAGE-E', common['type_task']['SAGEE']),
            ('TextMatching + SAGE-E', hybrid['type_task']['TextSAGEE']),
            ('LLM (DeepSeek)', ds['type_task']['LLMMultiStage']),
            ('LLM (GLM)', glm['type_task']['LLMMultiStage'])],
        'Fixed CDT contours, CSS disabled': [
            ('TextMatching', common['e2e_task']['CDT|TextMatching']),
            ('SAGE-E', common['e2e_task']['CDT|SAGEE']),
            ('TextMatching + SAGE-E', hybrid['e2e_task']['CDT|TextSAGEE']),
            ('LLM (DeepSeek)', ds['acd_ablation']['CDT|LLMMultiStage']),
            ('LLM (GLM)', glm['acd_ablation']['CDT|LLMMultiStage'])],
        'Complete CDT pipeline, CSS enabled (context only)': [
            ('LLM (DeepSeek) + CSS', ds['e2e_task']['CDT|LLMMultiStage']),
            ('LLM (GLM) + CSS', glm['e2e_task']['CDT|LLMMultiStage'])],
    }
    groups = dict(sorted(groups.items(), key=lambda item: 0 if item[0].startswith('Fixed CDT') else (1 if item[0].startswith('GT') else 2)))
    rows = []
    lines = ['# TextMatching + SAGE-E 实验结果', '',
             '实验日期：2026-12-14。由 `scripts/summarize_text_sagee.py` 从原始评分生成。', '',
             '协议：文字字典命中优先；未命中的空间使用既有五折 SAGE-E；GNN 保留完整房间图；'
             '两组新实验均关闭 CSS。140 张图，6,383 个参评 GT 空间，14 类，沿用原匹配与计分。', '',
             '正式评分使用冻结组件预测组合；随后使用原 SVG 文字和原折外权重重新执行两个分类器及新分类器，'
             '280 个图输入、9,160 个空间节点的首类别（按现行类别折叠）全部一致。', '',
             '展示安排：固定 CDT 且全部关闭 CSS 为主要分类实验，GT 为辅助分析。'
             '历史 GT 的 LLM 运行实际使用 CSS auto，DeepSeek / GLM 分别有 21 / 22 张图几何变化；'
             '下列 GT 历史分数须保留这一条件，统一 CSS-off 的 LLM 辅助比较待补。', '']
    for group, methods in groups.items():
        lines += [f'## {group}', '',
                  '| Method | Accuracy (%) | Macro-F1 (%) | Correct / GT | No label | Adjacency F1 (%) |',
                  '|---|---:|---:|---:|---:|---:|']
        for name, result in methods:
            agg = result['aggregate']
            assert agg['n_gt'] == 6383 and result['n_drawings'] == 140
            row = {'setting': group, 'method': name,
                   'accuracy_pct': 100 * agg['accuracy'],
                   'macro_f1_pct': 100 * agg['macro_f1'],
                   'correct': round(agg['accuracy'] * agg['n_gt']),
                   'n_gt': agg['n_gt'], 'no_label': agg['n_abstain'],
                   'adjacency_f1_pct': (100 * result['topology']['aggregate']['f1']
                                        if 'topology' in result else None)}
            rows.append(row)
            adjacent = f'{row["adjacency_f1_pct"]:.2f}' if row['adjacency_f1_pct'] is not None else '—'
            lines.append(f'| {name} | {row["accuracy_pct"]:.2f} | {row["macro_f1_pct"]:.2f} | '
                         f'{row["correct"]} / {row["n_gt"]} | {row["no_label"]} | {adjacent} |')
        lines.append('')
    lines += ['CDT 行的 No label 包含未恢复的 GT 空间，不能直接解释为分类器弃权次数。', '',
              '## 核对与解释', '',
              '- 四组原有 TextMatching / SAGE-E 对照重新评分，完整混淆矩阵与历史结果一致。',
              '- 两组新输出的空间几何和邻接均与其输入图一致；文字优先规则不读取 GT。',
              '- 固定 GT 组合基线的数值高于历史 LLM GT 输入运行，但 CSS 条件不同；统一固定 GT 条件下的分类排名待补实验。',
              '- 固定 CDT 且关闭 CSS 时，两种 LLM 的 accuracy 和 macro-F1 仍高于组合基线；这项比较隔离了 CSS 收益。',
              '- 完整流程数值用于交代最终输出，差距包含 CSS；本实验没有运行 TextSAGEE + CSS，不能据此断言其不可能达到相近效果。',
              '- GT 历史比较与固定 CDT 的条件不同，不能将排名变化单独归因于轮廓；SAGE-E 沿用在 GT 轮廓训练的原五折权重。', '',
              '## 路由计数', '', '| Setting | Predicted nodes | Text first | SAGE-E fallback |',
              '|---|---:|---:|---:|']
    for name, run in manifest['runs'].items():
        totals = run['totals']
        lines.append(f'| {name} | {totals["spaces"]} | {totals["text_spaces"]} | {totals["sagee_fallback_spaces"]} |')
    lines += ['', '节点数与参评 GT 分母含义不同；分母仍为统一评估器的 6,383。', '',
              '## 复现', '', '在 CAD2Graph 目录下运行（Windows Anaconda）：', '', '```powershell',
              "$env:PYTHONPATH=(Resolve-Path '.experiment_deps').Path",
              "$env:PYTHONIOENCODING='utf-8'",
              "$env:CAD2GRAPH_SKIP_DOTENV='1'",
              "$env:CAD2GRAPH_CONFIG='src/config/settings_v3.yaml'",
              "python scripts/run_text_sagee_benchmark.py --output output/v3/bench/text_sagee_reproduction",
              '```', '',
              '原始结果保存在 `scores.json`；逐图来源与 SHA-256 在 `manifest.json`；'
              '实际推理复核在 `inference_verification.json`；逐图预测在 `type_TextSAGEE/` 和 `e2e_CDT_TextSAGEE/`。', '']
    (OUT / 'results.md').write_text('\n'.join(lines), encoding='utf-8')
    with (OUT / 'comparison.csv').open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    provenance = {str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
                  for path in [*paths.values(), OUT / 'manifest.json', OUT / 'inference_verification.json', Path(__file__)]}
    (OUT / 'comparison.json').write_text(json.dumps({'rows': rows, 'sources_sha256': provenance},
                                                   ensure_ascii=False, indent=2), encoding='utf-8')
    print('\n'.join(lines[:36]))


if __name__ == '__main__':
    main()
