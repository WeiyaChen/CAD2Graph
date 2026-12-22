"""Offline paired CDT replay with archived per-drawing Flash text mappings."""
import argparse
import copy
import subprocess
import sys
from collections import Counter, defaultdict
from contextlib import redirect_stdout
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.run_full_evidence_benchmark import (
    read, write, sha, spaces, labels, geometry, adjacency, SemanticEnricher,
    GraphEnrichmentPipeline, load_svg, parse_svg_texts, FullEvidenceClassifier,
)
from scripts.audit_css_anchors import BENCH, OLD, OUT, MODEL, example
from src.spatial.domain import SpaceTypePrediction, TextAnnotation
from src.spatial.anchor_completion import complete_anchors


class ArchivedText:
    def __init__(self, old, annotations):
        positions = {(note.raw_text, tuple(note.point)) for note in annotations}
        choices = defaultdict(set)
        for node in spaces(old).values():
            for anchor in node.get('props:textAnchors', []):
                raw = anchor['raw_text']
                assert (raw, tuple(anchor['coordinates'])) in positions, anchor
                choices[raw].add(anchor['std_label'].removeprefix('bldg:'))
        self.mapping = {name: next(iter(values)) for name, values in choices.items() if len(values) == 1}
        self.conflicts = sorted(name for name, values in choices.items() if len(values) > 1)
        self.used = {}

    def normalize(self, names):
        self.used = {name: self.mapping[name] for name in names if name in self.mapping}
        return self.used


def replay(base, out, key, manifest, counts):
    trace = base / 'traces' / key
    svg = ROOT / 'input_data/v3/svg' / (key + '.svg')
    prior = OLD / (key + '_pre_acd.jsonld')
    assert sha(svg) == manifest['identity']['source_sha256'][svg.relative_to(ROOT).as_posix()]
    assert sha(trace / 'pre_css.jsonld') == manifest['completed'][key]['pre_css_sha256']
    pre, old = read(trace / 'pre_css.jsonld'), read(prior)
    assert geometry(old) == geometry(pre), key
    tree, _ = load_svg(str(svg))
    texts = [{'text': row['text'], 'point': row['coords']} for row in parse_svg_texts(tree)]
    engine = SemanticEnricher(pre, texts)
    contours, notes = engine._build_contours(), engine._build_texts()
    normalizer = ArchivedText(old, notes)
    predictions = []
    for entry in read(trace / 'predictions.json'):
        if entry['annotation']:
            entry['annotation'] = TextAnnotation(**entry['annotation'])
        predictions.append(SpaceTypePrediction(**entry))
    initial = {rid: labels(node) for rid, node in spaces(pre).items()}
    counts.update(drawings=1, initial=len(initial), multi=sum(len(types) >= 2 for types in initial.values()))
    info = dict(prior_sha256=sha(prior), predictions_sha256=sha(trace / 'predictions.json'),
                conflicts=normalizer.conflicts, output_sha256={})
    for variant, locations in [('LabelsOnly', False), ('Anchored', True)]:
        completed = complete_anchors(contours, notes, predictions, normalizer, locations=locations)
        extra = completed[len(predictions):]
        branch = copy.deepcopy(pre)
        SemanticEnricher(branch, texts)._apply_predictions(extra)
        current = {rid: labels(node) for rid, node in spaces(branch).items()}
        assert all(current[rid][:len(types)] == types and current[rid][:1] == types[:1]
                   for rid, types in initial.items())
        if not locations:
            control = current
        else:
            assert current == control
            info['added_multi'] = [rid for rid in initial if len(initial[rid]) < 2 <= len(current[rid])]
            info['mapping'] = normalizer.used
            counts.update(added_multi=len(info['added_multi']), added_anchors=len(extra))
        for mode in (['on', 'off'] if locations else ['on']):
            final = GraphEnrichmentPipeline(copy.deepcopy(branch), texts, classifier=FullEvidenceClassifier).run_post_acd(acd_mode=mode)
            if mode == 'off':
                assert geometry(final) == geometry(pre) and adjacency(final) == adjacency(pre)
                folder = 'ablation_acd_off_CDT_Anchored'
            else:
                folder = 'e2e_CDT_' + variant
                post = spaces(final)
                info[variant + '_split'] = sorted(set(initial) - set(post))
                counts[variant + '_split'] += len(info[variant + '_split'])
                counts[variant + '_spaces'] += len(post)
            for suffix, graph in [('.jsonld', final), ('_pre_acd.jsonld', branch)]:
                target = out / folder / (key + suffix)
                write(target, graph)
                info['output_sha256'][target.relative_to(out).as_posix()] = sha(target)
    return info


def run(model):
    base, out = BENCH / 'full_evidence_20261214' / model / 'CDT', OUT / model
    manifest = read(base / 'manifest.json')
    assert manifest['status'] == 'completed' and len(manifest['completed']) == 140
    assert sha(base / 'scores.json') == manifest['scores_sha256']
    for path, digest in manifest['identity']['code_sha256'].items():
        assert sha(ROOT / path) == digest, path
    out.mkdir(parents=True, exist_ok=True)
    counts, records = Counter(), {}
    with (out / 'replay.log').open('w', encoding='utf-8') as log:
        for key in sorted(manifest['completed']):
            with redirect_stdout(log):
                records[key] = replay(base, out, key, manifest, counts)
            if len(records) % 20 == 0:
                print(model, len(records), flush=True)
    assert counts['initial'] == 2773
    code = [Path(__file__), ROOT / 'src/spatial/anchor_completion.py', ROOT / 'scripts/audit_css_anchors.py']
    write(out / 'manifest.json', dict(base=model, archived_normalizer=MODEL, base_manifest_sha256=sha(base / 'manifest.json'),
          code_sha256={path.relative_to(ROOT).as_posix(): sha(path) for path in code}, counts=counts, records=records))
    with (out / 'evaluation.log').open('w', encoding='utf-8') as log:
        subprocess.run([sys.executable, str(ROOT / 'scripts/evaluate_benchmark.py'), '--bench-dir', str(out),
                        '--gt-dir', str(ROOT / 'output/v3/gt'), '--label-space-from', str(ROOT / 'data/v3/cad2graph_sagee_gtc.labels.json'),
                        '--out-json', str(out / 'scores.json')], stdout=log, stderr=subprocess.STDOUT, check=True)
    scores, original = read(out / 'scores.json'), read(base / 'scores.json')
    off = scores['acd_ablation']['CDT|Anchored']
    assert off['confusion_matrix'] == original['acd_ablation']['CDT|FullEvidence']['confusion_matrix']
    rows = {'off': off, 'original': original['e2e_task']['CDT|FullEvidence'], **scores['e2e_task']}
    assert all(row['n_drawings'] == 140 and row['breakdown']['n_gt'] == 6383 for row in rows.values())
    summary = {name: {**row['breakdown'], 'macro_f1': row['aggregate']['macro_f1']} for name, row in rows.items()}
    case = {variant: example(read(out / ('e2e_CDT_' + variant) / '2suite (2).jsonld')) for variant in ['LabelsOnly', 'Anchored']}
    write(out / 'summary.json', dict(counts=counts, scores=summary, case=case, off_confusion_identical=True,
                                     scores_sha256=sha(out / 'scores.json')))
    print(model, counts, summary, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model', choices=[MODEL, 'Qwen3.7-Plus'])
    run(parser.parse_args().model)
