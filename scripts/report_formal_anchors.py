"""Package checked formal method scores and paired anchor interventions."""
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.normalize_formal_anchors import MODELS, SOURCE, DEST, read, sha, write
from scripts.run_full_evidence_benchmark import spaces
from scripts.audit_css_anchors import example
from scripts import package_full_evidence as tables


def changes(first, second, metric):
    assert set(first) == set(second) and len(first) == 140
    delta = [second[key][metric] - first[key][metric] for key in first]
    return dict(improved=sum(value > 1e-9 for value in delta), equal=sum(abs(value) <= 1e-9 for value in delta),
                decreased=sum(value < -1e-9 for value in delta))


def metrics(model, condition, mode, row):
    assert row['n_drawings'] == 140 and row['aggregate']['n_gt'] == 6383
    score = row['aggregate']
    return dict(model=model, contour=condition, CSS=mode, correct=round(score['accuracy'] * 6383),
                accuracy=score['accuracy'], macro_f1=score['macro_f1'],
                coverage=row.get('breakdown', {}).get('contour_coverage'),
                adjacency_f1=row.get('topology', {}).get('aggregate', {}).get('f1'))


def main():
    main_rows, stages, pairs, identities, examples = [], [], {}, {}, {}
    for model in MODELS:
        for condition in ('GT', 'CDT', 'VecFloorSeg'):
            base = SOURCE / model / condition
            out = DEST / model / condition
            manifest = read(out / 'manifest.json')
            verify = read(DEST / 'verification' / model / (condition + '.json'))
            assert manifest['status'] == 'completed' and verify['passed'] and len(manifest['completed']) == 140
            assert sha(out / 'manifest.json') == verify['manifest_sha256']
            assert sha(out / 'scores.json') == verify['scores_sha256'] == manifest['scores_sha256']
            assert sha(base / 'scores.json') == verify['upstream']
            assert sha(base / 'manifest.json') == manifest['identity']['frozen_manifest_sha256']
            for rel, digest in manifest['identity']['code_sha256'].items():
                assert sha(ROOT / rel) == digest
            query = SOURCE / 'component_ablation' / model / condition
            assert sha(query / 'scores.json') == read(query / 'manifest.json')['scores_sha256']
            identities[model + '|' + condition] = verify['manifest_sha256']
            scores = read(out / 'scores.json')
            off = tables.get(scores, condition, 'FullEvidence')
            main_rows.append(metrics(model, condition, 'off', off))
            if condition == 'GT':
                continue
            original = tables.get(read(base / 'scores.json'), condition, 'FullEvidence', True)
            labels = tables.get(scores, condition, 'LabelsOnly', True)
            on = tables.get(scores, condition, 'FullEvidence', True)
            main_rows.append(metrics(model, condition, 'on', on))
            for stage, row in [('None', original), ('Labels only', labels), ('Labels and coordinates', on)]:
                stages.append(dict(stage=stage, **metrics(model, condition, 'on', row)))
            folder = out / ('e2e_' + condition + '_FullEvidence')
            geometry = Counter()
            for key in manifest['completed']:
                first = set(spaces(read(folder / (key + '_pre_acd.jsonld'))))
                last = set(spaces(read(folder / (key + '.jsonld'))))
                geometry.update(initial_spaces=len(first), final_spaces=len(last), replaced_parents=len(first-last),
                                created_children=len(last-first), drawings_with_splits=int(bool(first-last)))
            pairs[model + '|' + condition] = dict(css_geometry_counts=geometry,
                per_drawing_accuracy=changes(off['per_drawing'], on['per_drawing'], 'accuracy'),
                per_drawing_adjacency_f1=changes(off['topology']['per_drawing'], on['topology']['per_drawing'], 'f1'),
                completion_accuracy=changes(original['per_drawing'], on['per_drawing'], 'accuracy'),
                added_multi=manifest['counts']['added_multi'], new_anchors=manifest['counts']['new_anchors'],
                off_breakdown=off['breakdown'], on_breakdown=on['breakdown'])
            if condition == 'CDT':
                examples[model] = {suffix: example(read(folder / ('2suite (2)' + suffix)))
                                   for suffix in ['_pre_acd.jsonld', '.jsonld']}
    write(DEST / 'paired_diagnostics.json', pairs)
    write(DEST / 'example.json', examples)
    write(DEST / 'summary.json', dict(complete=True, rows=main_rows, stages=stages, manifests=identities))
    tables.main(anchored=True)
    tables.csvfile('anchor_ablation', stages)
    pct = lambda value: tables.pct(value) if value is not None else '—'
    def display(row, kind):
        return [tables.SHORT[row['model']], row['contour'], row[kind], row['correct'],
                *[pct(row[name]) for name in ('accuracy', 'macro_f1', 'coverage', 'adjacency_f1')]]
    headers = ['Model', 'Contour', 'CSS', 'Correct', 'Accuracy', 'Macro-F1', 'Coverage', 'Adjacency F1']
    def markdown(data):
        return '\n'.join('| ' + ' | '.join(map(str, row)) + ' |' for row in data)
    report = ['# 证据仲裁与文字锚点补全：正式结果', '',
              '每组 140 张图，6,383 个参评 GT。除正确数外，指标单位均为 %。模型独立归一化，继承同一模型的仲裁输出。', '',
              markdown([headers, ['---'] * 8] + [display(row, 'CSS') for row in main_rows]), '',
              '## 锚点补全消融（均启用 CSS）', '']
    headers[2] = 'Completion'
    report.append(markdown([headers, ['---'] * 8] + [display(row, 'stage') for row in stages]))
    report.extend(['', 'None 为同一上游运行未补全时的结果；Labels only 追加类别但不追加坐标。两种补全方式的有序类别逐空间一致。', '',
                   '[全部表格与协议](paper_tables/README.md) · [逐图统计](paired_diagnostics.json) · [主卧室案例](example.json)'])
    (DEST / 'results.md').write_text('\n'.join(report) + '\n', encoding='utf-8')
    section = tables.table('anchor_ablation', ['Model', 'Contour', 'Completion', r'Accuracy (\%)', r'Macro-F1 (\%)'],
                 [[tables.SHORT[row['model']], row['contour'], row['stage'], pct(row['accuracy']), pct(row['macro_f1'])] for row in stages],
                 'Anchor completion with CSS enabled. Both completion variants retain identical ordered functional labels.')
    with (tables.OUT / 'README.md').open('a', encoding='utf-8') as report_file:
        report_file.write('\n' + section + '\n')
    sources = read(tables.OUT / 'sources.json')
    sources['anchor_report_sha256'] = sha(__file__)
    for model in MODELS:
        for condition in ('CDT', 'VecFloorSeg'):
            path = SOURCE / model / condition / 'scores.json'
            sources['source_sha256'][path.relative_to(ROOT).as_posix()] = sha(path)
    write(tables.OUT / 'sources.json', sources)
    files = [path for path in tables.OUT.iterdir() if path.is_file()]
    write(DEST / 'completion_check.json', dict(complete=True, manifests=identities, script=sha(__file__),
          sha256={path.relative_to(DEST).as_posix(): sha(path) for path in files + [DEST / name for name in
                  ('results.md', 'paired_diagnostics.json', 'summary.json', 'example.json')]}))
    print('\n'.join(report))


if __name__ == '__main__':
    main()
