"""Run the selected method from verified frozen pre-completion predictions."""
import argparse
import copy
import subprocess
import sys
from collections import Counter
from contextlib import redirect_stdout
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.normalize_formal_anchors import SOURCE, DEST, MODELS, BENCH, svg_inputs, validate
from scripts.run_full_evidence_benchmark import (
    read, write, sha, spaces, labels, geometry, adjacency, SemanticEnricher,
    GraphEnrichmentPipeline, evaluator)
from src.spatial.anchor_completion import AnchorCompletedClassifier
from src.spatial.domain import SpaceTypePrediction, TextAnnotation
from src.spatial.sagee.labels import LabelSpace

LABELS = ROOT / 'data/v3/cad2graph_sagee_gtc.labels.json'
GT = ROOT / 'output/v3/gt'


class VerifiedMapping:
    def __init__(self, model, path, names, digest):
        self.names = names
        record = read(path)
        self.mapping = validate(record, model, names, digest)
        assert self.mapping == record['mapping']
        if names:
            assert record['response']['model'] == model, record['response']['model']

    def normalize(self, names):
        assert names == self.names
        return self.mapping


def materialize(model, condition, key, source, counts):
    base = SOURCE / model / condition
    out = DEST / model / condition
    trace = base / 'traces' / key
    prior = source['completed'][key]
    assert sha(trace / 'pre_css.jsonld') == prior['pre_css_sha256']
    pre = read(trace / 'pre_css.jsonld')
    texts, names, digest = svg_inputs(key)
    assert source['identity']['source_sha256']['input_data/v3/svg/' + key + '.svg'] == digest
    record = out.parent / 'normalization' / (key + '.json')
    normalizer = VerifiedMapping(model, record, names, digest)
    predictions = []
    for entry in read(trace / 'predictions.json'):
        if entry['annotation']:
            entry['annotation'] = TextAnnotation(**entry['annotation'])
        predictions.append(SpaceTypePrediction(**entry))
    off = 'type_FullEvidence' if condition == 'GT' else 'ablation_acd_off_' + condition + '_FullEvidence'
    rawpath = base / off / (key + '_raw.jsonld')
    assert sha(rawpath) == prior['output_sha256'][rawpath.relative_to(base).as_posix()]
    raw = read(rawpath)
    engine = SemanticEnricher(copy.deepcopy(raw), texts)
    contours, notes = engine._build_contours(), engine._build_texts()
    engine._apply_predictions(predictions)
    initial = {rid: labels(node) for rid, node in spaces(pre).items()}
    assert geometry(raw) == geometry(pre) and not any(labels(node) for node in spaces(raw).values())
    for rid, node in spaces(pre).items():
        restored = engine.space_cache[rid]
        assert labels(restored) == initial[rid]
        assert restored.get('props:textAnchors', []) == node.get('props:textAnchors', [])
    counts.update(drawings=1, input_spaces=len(initial), nonempty=int(bool(names)), missing=len(names),
                  mapped=len(normalizer.mapping), original_multi=sum(len(row) >= 2 for row in initial.values()))
    info = dict(mapping_sha256=sha(record), upstream_predictions_sha256=sha(trace / 'predictions.json'), output_sha256={})

    def save(path, value):
        write(path, value)
        info['output_sha256'][path.relative_to(out).as_posix()] = sha(path)

    for locations in ([True] if condition == 'GT' else [True, False]):
        completed = AnchorCompletedClassifier.complete(contours, notes, predictions, normalizer, locations=locations)
        extra = completed[len(predictions):]
        branch = copy.deepcopy(pre)
        SemanticEnricher(branch, texts)._apply_predictions(extra)
        current = {rid: labels(node) for rid, node in spaces(branch).items()}
        assert all(current[rid][:1] == row[:1] and current[rid][:len(row)] == row for rid, row in initial.items())
        if locations:
            full = current
            info['added_multi'] = [rid for rid, row in initial.items() if len(row) < 2 <= len(current[rid])]
            counts.update(added_multi=len(info['added_multi']), new_anchors=len(extra))
            save(out / 'traces' / key / 'predictions.json', [asdict(row) for row in completed])
            folders = [(off, 'off')]
            if condition != 'GT':
                folders.append(('e2e_' + condition + '_FullEvidence', 'on'))
        else:
            assert current == full
            folders = [('e2e_' + condition + '_LabelsOnly', 'on')]
        for folder, mode in folders:
            final = GraphEnrichmentPipeline(copy.deepcopy(branch), texts, classifier=AnchorCompletedClassifier).run_post_acd(acd_mode=mode)
            if mode == 'off':
                assert geometry(final) == geometry(raw) and adjacency(final) == adjacency(raw)
            else:
                counts[folder + '_spaces'] += len(spaces(final))
                counts[folder + '_split'] += len(set(initial) - set(spaces(final)))
            save(out / folder / (key + '.jsonld'), final)
            prepath = out / folder / (key + '_pre_acd.jsonld')
            save(prepath, branch)
            if locations:
                if mode == 'off':
                    info['pre_css_sha256'] = sha(prepath)
                assert sha(prepath) == info['pre_css_sha256']
    return info


def run(model, condition):
    base, out = SOURCE / model / condition, DEST / model / condition
    source = read(base / 'manifest.json')
    verification = read(SOURCE / 'verification' / model / (condition + '.json'))
    assert source['status'] == 'completed' and len(source['completed']) == 140 and verification['passed']
    assert sha(base / 'scores.json') == source['scores_sha256'] == verification['scores_sha256']
    for group in ('source_sha256', 'code_sha256'):
        for path, digest in source['identity'][group].items():
            assert sha(ROOT / path) == digest, path
    expert = BENCH / 'common' / (('type_' if condition == 'GT' else 'e2e_' + condition + '_') + 'SAGEE')
    evaluator.validate_sagee_provenance({'name': expert.name, 'dir': str(expert)}, str(GT), str(LABELS),
                                       ('sample',), str(ROOT), ROOT / 'data/v3/holdout_gtc')
    out.mkdir(parents=True, exist_ok=True)
    code = [Path(__file__), ROOT / 'scripts/normalize_formal_anchors.py', ROOT / 'src/spatial/anchor_completion.py',
            ROOT / 'src/spatial/anchor_normalizer.py', ROOT / 'src/io/svg_parser.py', ROOT / 'src/io/svg_loader.py']
    for path in code:
        target = out / 'code_snapshot' / path.relative_to(ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(path.read_bytes())
    counts, records = Counter(), {}
    identity = dict(model=model, condition=condition, method='AnchorCompletedClassifier',
                    frozen_manifest_sha256=sha(base / 'manifest.json'),
                    code_sha256={path.relative_to(ROOT).as_posix(): sha(path) for path in code})
    manifest = dict(identity=identity, status='running', completed=records, counts=counts, errors={})
    write(out / 'manifest.json', manifest)
    with (out / 'materialize.log').open('w', encoding='utf-8') as log:
        for key in sorted(source['completed']):
            with redirect_stdout(log):
                records[key] = materialize(model, condition, key, source, counts)
            if len(records) % 35 == 0:
                print(model, condition, len(records), flush=True)
    write(out / 'manifest.json', manifest)
    with (out / 'evaluation.log').open('w', encoding='utf-8') as log:
        subprocess.run([sys.executable, str(ROOT / 'scripts/evaluate_benchmark.py'), '--bench-dir', str(out),
                        '--gt-dir', str(GT), '--label-space-from', str(LABELS), '--out-json', str(out / 'scores.json')],
                       stdout=log, stderr=subprocess.STDOUT, check=True)
    scores, before = read(out / 'scores.json'), read(base / 'scores.json')
    section, method = ('type_task', 'FullEvidence') if condition == 'GT' else ('acd_ablation', condition + '|FullEvidence')
    assert scores[section][method]['confusion_matrix'] == before[section][method]['confusion_matrix']
    assert scores[section][method]['per_drawing'] == before[section][method]['per_drawing']
    checks = []
    for group, prefix in [('type_task', 'type_'), ('acd_ablation', 'ablation_acd_off_'), ('e2e_task', 'e2e_')]:
        for label, row in scores[group].items():
            name = prefix + label.replace('|', '_')
            check = evaluator.evaluate_type({'dir': str(out / name)}, str(GT), sorted(scores['gt_paths']),
                                            evaluator.LabelSpace.load(str(LABELS)), .3)
            assert check['confusion_matrix'] == row['confusion_matrix']
            assert row['n_drawings'] == 140 and row['aggregate']['n_gt'] == 6383
            checks.append(name)
            print(name, round(100 * row['aggregate']['accuracy'], 3), flush=True)
    for key, row in records.items():
        for rel, digest in row['output_sha256'].items():
            assert sha(out / rel) == digest
        assert sha(out.parent / 'normalization' / (key + '.json')) == row['mapping_sha256']
    assert len(checks) == (1 if condition == 'GT' else 3)
    manifest.update(status='completed', scores_sha256=sha(out / 'scores.json'))
    write(out / 'manifest.json', manifest)
    write(DEST / 'verification' / model / (condition + '.json'),
          dict(passed=True, counts=counts, sagee_folds_revalidated=True, upstream=verification['scores_sha256'],
               off_confusion_and_per_drawing_identical=True, confusion_matrix_reproduced=checks,
               scores_sha256=manifest['scores_sha256'], manifest_sha256=sha(out / 'manifest.json')))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model', choices=MODELS)
    parser.add_argument('condition', choices=['GT', 'CDT', 'VecFloorSeg'])
    args = parser.parse_args()
    run(args.model, args.condition)
