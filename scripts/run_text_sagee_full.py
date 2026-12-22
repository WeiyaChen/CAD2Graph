"""Run the text-first SAGE-E cascade on the frozen v3 baseline predictions.

The original component predictions are replayed, not retrained or selected using
GT. Text hits (including their order and anchors) take priority; SAGE-E supplies
the remaining labels. The existing enrichment pipeline regenerates derived
properties with CSS disabled, and evaluate_benchmark.py performs all scoring.

Example (from CAD2Graph, with the project dependencies installed)::

    python scripts/run_text_sagee_benchmark.py

Outputs use the existing type_*/e2e_* JSON-LD and scores.json conventions, in a
separate directory. Existing predictions, scores and model weights are untouched.
"""
from __future__ import annotations

import argparse
import collections
import contextlib
import copy
import datetime
import json
import os
from pathlib import Path
import platform
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault('CAD2GRAPH_SKIP_DOTENV', '1')
os.environ.setdefault('CAD2GRAPH_CONFIG', str(ROOT / 'src/config/settings_v3.yaml'))

import numpy as np
import shapely

from scripts import evaluate_benchmark as evaluator
from src.enricher.enricher_pipeline import GraphEnrichmentPipeline
from src.enricher.semantic_enricher import SemanticEnricher
from src.experiment.holdout import sha256
from src.spatial.classifiers.text_sagee import text_first_predictions
from src.spatial.domain import SOURCE_LLM_INFERENCE, SpaceTypePrediction, TextAnnotation
from src.spatial.sagee.labels import LabelSpace, fold_label


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')


def node_types(node):
    types = node.get('@type') or []
    return [types] if isinstance(types, str) else types


def spaces(graph):
    nodes = [n for n in graph['@graph'] if 'bot:Space' in node_types(n)]
    result = {n['@id']: n for n in nodes}
    if len(nodes) != len(result):
        raise ValueError('Duplicate space identifiers')
    return result


def labels(node):
    return [t.split(':', 1)[1] for t in node_types(node) if t.startswith('bldg:')]


def geometry_signature(graph):
    return {key: node.get('geo:asWKT') for key, node in spaces(graph).items()}


def adjacency_signature(graph):
    return {key: sorted(ref['@id'] if isinstance(ref, dict) else ref
                        for ref in node.get('bot:adjacentZone', []))
            for key, node in spaces(graph).items()}


def replay_predictions(text_graph, sage_graph):
    """Recover original text decisions from anchors, before topology subtypes."""
    text, sage = [], []
    ts, ss = spaces(text_graph), spaces(sage_graph)
    if geometry_signature(text_graph) != geometry_signature(sage_graph):
        raise ValueError('Component predictions have different space IDs/geometry')
    for node_id, node in ts.items():
        anchors = node.get('props:textAnchors') or []
        for anchor in anchors:
            label = anchor['std_label'].removeprefix('bldg:')
            text.append(SpaceTypePrediction(
                node_id, [label], annotation=TextAnnotation(
                    raw_text=anchor['raw_text'], point=anchor['coordinates'],
                    standard_label=label)))
        stored = labels(node)
        if bool(stored) != bool(anchors):
            raise ValueError(f'{node_id}: text label/anchor presence differs')
        if anchors and stored[0] != anchors[0]['std_label'].removeprefix('bldg:'):
            raise ValueError(f'{node_id}: first text decision differs from stored label')
        stored_sage = labels(ss[node_id])
        if stored_sage:
            sage.append(SpaceTypePrediction(node_id, [stored_sage[0]],
                                             source=SOURCE_LLM_INFERENCE))
    return text, sage


def run(args):
    common, output = args.source.resolve(), args.output.resolve()
    if output.exists():
        raise FileExistsError(f'Use a new output directory to preserve previous runs: {output}')
    gt = ROOT / 'output/v3/gt'
    label_path = ROOT / 'data/v3/cad2graph_sagee_gtc.labels.json'
    folds = ROOT / 'data/v3/holdout_gtc'
    expected = set(read(common / 'manifest.json')['benchmark_keys'])
    space = LabelSpace.load(str(label_path))
    archive_scores = read(common / 'scores.json')
    if len(expected) != 140 or space.n_class != 14:
        raise ValueError('Expected the frozen v3 140-drawing / 14-class benchmark')
    stages = [('type_', 'GT'), ('e2e_CDT_', 'CDT'), ('e2e_VecFloorSeg_', 'VecFloorSeg')]
    for prefix, _ in stages:
        run_dir = common / (prefix + 'SAGEE')
        evaluator.validate_sagee_provenance(
            {'name': run_dir.name, 'dir': str(run_dir)}, str(gt), str(label_path),
            ('sample',), str(ROOT), folds)
        if set(evaluator._keys_in(str(common / (prefix + 'TextMatching')), str(gt), ('sample',))) != expected:
            raise ValueError('TextMatching drawing set is incomplete')

    output.mkdir(parents=True)
    manifest = {
        'generated_at': datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'status': 'running', 'benchmark_keys': sorted(expected),
        'method': 'TextSAGEE', 'css_enabled': False,
        'protocol': 'Frozen TextMatching decisions first; existing out-of-fold SAGE-E '
                    'predictions for spaces without text hits; full original GNN graph; '
                    'preserve text-label order; unchanged v3 evaluator.',
        'training': 'Reuse existing five-fold weights and predictions; no retraining.',
        'runtime': {'executable': sys.executable, 'python': platform.python_version(),
                    'numpy': np.__version__, 'shapely': shapely.__version__,
                    'geos': shapely.geos_version_string},
        'source_files': {}, 'runs': {}, 'control_checks': {},
    }

    def record(path):
        path = Path(path)
        manifest['source_files'][path.relative_to(ROOT).as_posix()] = sha256(path)

    for path in [Path(__file__), common / 'manifest.json', common / 'scores.json',
                 label_path, folds / 'folds.json', ROOT / 'src/config/settings_v3.yaml',
                 ROOT / 'scripts/evaluate_benchmark.py', ROOT / 'src/experiment/bench_metrics.py',
                 ROOT / 'src/enricher/semantic_enricher.py',
                 ROOT / 'src/enricher/enricher_pipeline.py',
                 ROOT / 'src/enricher/geometry_enricher.py',
                 ROOT / 'src/enricher/topology_enricher.py',
                 ROOT / 'src/spatial/classifiers/text_sagee.py',
                 ROOT / 'src/spatial/classifiers/text_matching.py',
                 ROOT / 'src/spatial/classifiers/normalizers.py',
                 ROOT / 'src/spatial/classifiers/matching.py',
                 ROOT / 'src/spatial/classifiers/sagee.py']:
        record(path)
    for path in sorted(folds.iterdir()):
        if path.is_file() and path.suffix in ('.npz', '.json'):
            record(path)
    for path in sorted(gt.glob('*.jsonld')):
        if evaluator.bm.drawing_key(str(path)) in expected:
            record(path)
    write(output / 'manifest.json', manifest)

    for prefix, contour in stages:
        destination = output / (prefix + 'TextSAGEE')
        destination.mkdir()
        rows = {}
        sage_dir = common / (prefix + 'SAGEE')
        paths = sorted(p for p in sage_dir.glob('*.jsonld') if not p.stem.endswith('_raw'))
        with (output / f'{contour}_replay.log').open('w', encoding='utf-8') as log:
            for index, sage_path in enumerate(paths, 1):
                key = evaluator.bm.drawing_key(str(sage_path))
                text_path = common / (prefix + 'TextMatching') / sage_path.name
                raw_path = sage_path.with_name(sage_path.stem + '_raw.jsonld')
                provenance_path = sage_path.with_name(sage_path.stem + '_provenance.json')
                for path in (sage_path, text_path, raw_path, provenance_path):
                    record(path)
                raw, text_graph, sage_graph = read(raw_path), read(text_path), read(sage_path)
                if geometry_signature(raw) != geometry_signature(sage_graph):
                    raise ValueError(f'{key}: raw and predicted polygons differ')
                if any(labels(n) for n in spaces(raw).values()):
                    raise ValueError(f'{key}: raw graph already contains space labels')
                text, sage = replay_predictions(text_graph, sage_graph)
                predictions = text_first_predictions(text, sage)
                chosen = {p.contour_id for p in text if p.types}
                # Replay through the existing writer and downstream enrichment;
                # do not leave stale door/suite properties from either component.
                with contextlib.redirect_stdout(log):
                    graph = copy.deepcopy(raw)
                    enricher = SemanticEnricher(graph, [])
                    enricher._apply_predictions(predictions)
                    pipeline = GraphEnrichmentPipeline(graph, [])
                    final = pipeline.run_post_acd(acd_mode='off')
                if geometry_signature(final) != geometry_signature(raw):
                    raise ValueError(f'{key}: cascade unexpectedly changed geometry')
                if adjacency_signature(final) != adjacency_signature(raw):
                    raise ValueError(f'{key}: cascade unexpectedly changed adjacency')
                # Also check every scored first label against the selected source.
                final_spaces, source_text, source_sage = spaces(final), spaces(text_graph), spaces(sage_graph)
                for node_id, node in final_spaces.items():
                    source = source_text[node_id] if node_id in chosen else source_sage[node_id]
                    first = lambda n: fold_label(labels(n)[0], space.folding) if labels(n) else None
                    if first(node) != first(source):
                        raise ValueError(f'{key}/{node_id}: first-label replay differs')
                write(destination / sage_path.name, final)
                write(destination / raw_path.name, raw)
                provenance = read(provenance_path)
                provenance.update({'classifier': 'TextSAGEE', 'css_enabled': False,
                                   'text_source_sha256': sha256(text_path),
                                   'sagee_source_sha256': sha256(sage_path),
                                   'raw_source_sha256': sha256(raw_path)})
                write(destination / provenance_path.name, provenance)
                rows[key] = {'spaces': len(final_spaces), 'text_spaces': len(chosen),
                             'sagee_fallback_spaces': len(final_spaces) - len(chosen),
                             'fold': provenance['fold']}
                if index % 20 == 0 or index == len(paths):
                    print(f'{contour}: {index}/{len(paths)} drawings replayed', flush=True)
        manifest['runs'][destination.name] = {
            'contour': contour, 'classifier': 'TextSAGEE', 'n_drawings': len(rows),
            'per_drawing': rows,
            'totals': {field: sum(r[field] for r in rows.values())
                       for field in ('spaces', 'text_spaces', 'sagee_fallback_spaces')},
        }
        write(output / 'manifest.json', manifest)

    # Rescore the four source controls with the current evaluator and require
    # exact confusion-matrix agreement before comparing new and archived scores.
    for prefix, contour in stages:
        for classifier in ('TextMatching', 'SAGEE'):
            name = prefix + classifier
            result = evaluator.evaluate_type({'dir': str(common / name)}, str(gt),
                                             sorted(expected), space, 0.3)
            archived = (archive_scores['type_task'][classifier] if contour == 'GT'
                        else archive_scores['e2e_task'][f'{contour}|{classifier}'])
            if result['confusion_matrix'] != archived['confusion_matrix']:
                raise ValueError(f'{name}: current evaluator does not reproduce archived control')
            manifest['control_checks'][name] = {
                'confusion_matrix_identical': True,
                'n_drawings': result['n_drawings'], 'aggregate': result['aggregate']}
            print(f'Control reproduced: {name}, accuracy={result["aggregate"]["accuracy"]:.6f}', flush=True)
            write(output / 'manifest.json', manifest)

    command = [sys.executable, str(ROOT / 'scripts/evaluate_benchmark.py'),
               '--bench-dir', str(output), '--gt-dir', str(gt),
               '--label-space-from', str(label_path), '--folds-dir', str(folds),
               '--out-json', str(output / 'scores.json')]
    with (output / 'evaluation.log').open('w', encoding='utf-8') as log:
        subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)
    scores = read(output / 'scores.json')
    for result in (scores['type_task']['TextSAGEE'], scores['e2e_task']['CDT|TextSAGEE']):
        if result['n_drawings'] != 140 or result['aggregate']['n_gt'] != 6383:
            raise ValueError('Incomplete benchmark denominator')
    manifest.update(status='completed', scores_sha256=sha256(output / 'scores.json'),
                    finished_at=datetime.datetime.now(datetime.timezone.utc).isoformat())
    # Verify input artifacts were not modified during this run.
    for rel, digest in manifest['source_files'].items():
        if sha256(ROOT / rel) != digest:
            raise ValueError(f'Source changed during experiment: {rel}')
    write(output / 'manifest.json', manifest)
    print(json.dumps({
        'GT': scores['type_task']['TextSAGEE']['aggregate'],
        'CDT': scores['e2e_task']['CDT|TextSAGEE']['aggregate'],
        'CDT_breakdown': scores['e2e_task']['CDT|TextSAGEE']['breakdown'],
        'CDT_adjacency': scores['e2e_task']['CDT|TextSAGEE']['topology']['aggregate'],
    }, ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=ROOT / 'output/v3/bench/common')
    parser.add_argument('--output', type=Path, default=ROOT / 'output/v3/bench/full_evidence_20261214/common')
    run(parser.parse_args())


if __name__ == '__main__':
    main()
