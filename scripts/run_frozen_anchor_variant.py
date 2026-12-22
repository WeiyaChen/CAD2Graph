"""Materialize iteration 3 from saved V2 outputs with immutable dictionary anchors.

No API call, resampling, or GT-based routing occurs. The existing evaluator alone
uses GT labels. Run only after authorization, when both V2 normalized runs finish.
Input supports iteration_02/{GT,CDT}/normalized or a separate {GT,CDT} replay root.
"""
from __future__ import annotations

import argparse
import contextlib
import copy
import datetime
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault('CAD2GRAPH_SKIP_DOTENV', '1')
os.environ.setdefault('CAD2GRAPH_CONFIG', str(ROOT / 'src/config/settings_v3.yaml'))

from src.enricher.semantic_enricher import SemanticEnricher
from src.enricher.enricher_pipeline import GraphEnrichmentPipeline
from src.spatial.domain import SpaceTypePrediction, TextAnnotation, SOURCE_LLM_INFERENCE
from src.spatial.classifiers.frozen_anchors import preserve_dictionary_anchors


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')
    tmp.replace(path)


def types(node):
    result = node.get('@type', [])
    return [result] if isinstance(result, str) else result


def spaces(graph):
    return {n['@id']: n for n in graph['@graph'] if 'bot:Space' in types(n)}


def labels(node):
    return [t.removeprefix('bldg:') for t in types(node) if t.startswith('bldg:')]


def geometry(graph):
    return {rid: n.get('geo:asWKT') for rid, n in spaces(graph).items()}


def adjacency(graph):
    return {rid: sorted(r.get('@id') if isinstance(r, dict) else r
                        for r in n.get('bot:adjacentZone', [])) for rid, n in spaces(graph).items()}


def dictionary_predictions(graph):
    result = []
    for rid, node in spaces(graph).items():
        anchors = node.get('props:textAnchors') or []
        stored = labels(node)
        if bool(stored) != bool(anchors):
            raise ValueError(f'Dictionary labels/anchor presence differ: {rid}')
        for anchor in anchors:
            category = anchor['std_label'].removeprefix('bldg:')
            result.append(SpaceTypePrediction(rid, [category], annotation=TextAnnotation(
                anchor['raw_text'], anchor['coordinates'], category)))
        anchor_labels = list(dict.fromkeys(a['std_label'].removeprefix('bldg:') for a in anchors))
        if anchor_labels and stored[:len(anchor_labels)] != anchor_labels:
            raise ValueError(f'Dictionary label order differs from anchor order: {rid}')
    return result


def model_predictions(initial, final, audit):
    """Recover only model labels, excluding downstream derived room subtypes."""
    ids = set(spaces(final))
    output = {rid: [] for rid in ids}
    if 'protocol_failure' not in audit:
        for p in initial:
            output[p.contour_id].extend(v for v in p.types if v not in output[p.contour_id])
        for row in audit['reviews']:
            rid = row['room_id']
            if rid not in output:
                raise ValueError('Audit references an unknown room')
            output[rid] = list(row['effective_types'])
    for rid, node in spaces(final).items():
        stored = labels(node)
        values = output[rid]
        if stored[:len(values)] != values or (not values and stored):
            raise ValueError(f'Normalized effective labels disagree with stored graph: {rid}')
    return [SpaceTypePrediction(rid, values, source=SOURCE_LLM_INFERENCE)
            for rid, values in output.items()]


def materialize(raw, predictions):
    graph = copy.deepcopy(raw)
    SemanticEnricher(graph, [])._apply_predictions(predictions)
    result = GraphEnrichmentPipeline(graph, []).run_post_acd(acd_mode='off')
    assert geometry(result) == geometry(raw), 'Geometry changed'
    assert adjacency(result) == adjacency(raw), 'Adjacency changed'
    return result


def run(args):
    source_root = args.source.resolve()
    output_root = args.output.resolve()
    if output_root.exists():
        raise FileExistsError('Use a fresh output directory; preserve previous experiments')
    plans = []
    for condition in args.conditions:
        source = source_root / condition
        if (source / 'normalized').is_dir():
            source /= 'normalized'
        source_manifest = read(source / 'manifest.json')
        if source_manifest['status'] not in ('completed', 'completed_with_protocol_failures'):
            raise ValueError(f'{condition} normalized run is not complete')
        if source_manifest.get('n_drawings') != 140 or source_manifest.get('css_enabled') is not False:
            raise ValueError('Unexpected source protocol')
        if sha(source / 'scores.json') != source_manifest['scores_sha256']:
            raise ValueError('Source score hash mismatch')
        prefix = 'type_' if condition == 'GT' else 'e2e_CDT_'
        common = ROOT / 'output/v3/bench/common' / (prefix + 'TextMatching')
        files = sorted(common.glob('*_raw.jsonld'))
        assert len(files) == 140
        for path in files:
            key = path.name.removesuffix('_raw.jsonld')
            for needed in (source / (prefix + 'EvidenceAgent') / (key + '.jsonld'),
                           source / 'faithfulness_audit' / (key + '.json'),
                           common / (key + '.jsonld')):
                if not needed.is_file():
                    raise FileNotFoundError(needed)
        plans.append((condition, source, prefix, common, files))

    code_paths = [Path(__file__), ROOT / 'src/spatial/classifiers/frozen_anchors.py',
                  ROOT / 'src/spatial/domain.py', ROOT / 'src/enricher/semantic_enricher.py',
                  ROOT / 'src/enricher/enricher_pipeline.py', ROOT / 'src/enricher/geometry_enricher.py',
                  ROOT / 'src/enricher/topology_enricher.py', ROOT / 'src/enricher/acd_processor.py',
                  ROOT / 'src/config/settings_v3.yaml', ROOT / 'scripts/evaluate_benchmark.py',
                  ROOT / 'src/experiment/bench_metrics.py']
    code_hashes = {p.relative_to(ROOT).as_posix(): sha(p) for p in code_paths}
    for condition, source, prefix, common, files in plans:
        output = output_root / condition
        agent_dir, initial_dir = output / (prefix + 'EvidenceAgent'), output / (prefix + 'TextMatchingInitial')
        inputs = {}

        def record(path):
            inputs[path.relative_to(ROOT).as_posix()] = sha(path)

        for path in (source / 'manifest.json', source / 'scores.json',
                     ROOT / 'output/v3/bench/common/scores.json'):
            record(path)
        for path in files:
            key = path.name.removesuffix('_raw.jsonld')
            for p in (path, common / (key + '.jsonld'),
                      source / (prefix + 'EvidenceAgent') / (key + '.jsonld'),
                      source / (prefix + 'EvidenceAgent') / path.name,
                      source / 'faithfulness_audit' / (key + '.json')):
                record(p)
        scoring_inputs = [ROOT / 'data/v3/cad2graph_sagee_gtc.labels.json',
                          *sorted((ROOT / 'output/v3/gt').glob('*.jsonld'))]
        manifest = {'status': 'running', 'created_at': datetime.datetime.now(datetime.timezone.utc).isoformat(),
                    'identity': {'model': 'DeepSeek-V4-Flash-0731', 'condition': condition,
                                 'variant': 'frozen_dictionary_anchors', 'css_enabled': False,
                                 'initial_method': 'DictionaryTextMatching', 'n_drawings': 140,
                                 'api_calls_added': 0, 'code_sha256': code_hashes,
                                 'source_sha256': inputs,
                                 'scoring_only_sha256': {p.relative_to(ROOT).as_posix(): sha(p) for p in scoring_inputs}},
                    'protocol': 'Retain all dictionary anchors; unchanged V2 effective types for unanchored rooms. No new model sampling.',
                    'completed': {}, 'errors': {}}
        write(output / 'manifest.json', manifest)
        for path in code_paths:
            snapshot = output / 'code_snapshot' / path.relative_to(ROOT)
            snapshot.parent.mkdir(parents=True, exist_ok=True)
            snapshot.write_bytes(path.read_bytes())
        with (output / 'materialization.log').open('w', encoding='utf-8') as log:
            for raw_path in files:
                key = raw_path.name.removesuffix('_raw.jsonld')
                raw, text_final = read(raw_path), read(common / (key + '.jsonld'))
                v2_final = read(source / (prefix + 'EvidenceAgent') / (key + '.jsonld'))
                v2_raw = read(source / (prefix + 'EvidenceAgent') / raw_path.name)
                audit = read(source / 'faithfulness_audit' / (key + '.json'))
                assert not any(labels(n) for n in spaces(raw).values()), 'Raw contains categories'
                assert geometry(raw) == geometry(text_final) == geometry(v2_final) == geometry(v2_raw)
                assert adjacency(raw) == adjacency(v2_raw), 'V2 uses a different input graph'
                initial = dictionary_predictions(text_final)
                model = model_predictions(initial, v2_final, audit)
                gated = preserve_dictionary_anchors(initial, model)
                with contextlib.redirect_stdout(log):
                    initial_final = materialize(raw, initial)
                    final = materialize(raw, gated)
                frozen = {p.contour_id for p in initial if p.types}
                final_nodes = spaces(final)
                for rid, node in spaces(v2_final).items():
                    expected = labels(spaces(text_final)[rid]) if rid in frozen else labels(node)
                    assert labels(final_nodes[rid])[:1] == expected[:1], 'Scored first label changed unexpectedly'
                paths = [agent_dir / (key + '.jsonld'), agent_dir / raw_path.name,
                         initial_dir / (key + '.jsonld'), initial_dir / raw_path.name]
                for path, value in zip(paths, (final, raw, initial_final, raw)):
                    write(path, value)
                manifest['completed'][key] = {
                    'n_spaces': len(final_nodes), 'frozen_anchor_spaces': len(frozen),
                    'inherited_protocol_failure': audit.get('protocol_failure'),
                    'changed_first_labels': [rid for rid in final_nodes
                        if labels(final_nodes[rid])[:1] != labels(spaces(v2_final)[rid])[:1]],
                    'output_sha256': {p.relative_to(output).as_posix(): sha(p) for p in paths}}
        command = [sys.executable, str(ROOT / 'scripts/evaluate_benchmark.py'), '--bench-dir', str(output),
                   '--gt-dir', str(ROOT / 'output/v3/gt'), '--label-space-from',
                   str(ROOT / 'data/v3/cad2graph_sagee_gtc.labels.json'), '--out-json', str(output / 'scores.json')]
        with (output / 'evaluation.log').open('w', encoding='utf-8') as log:
            subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)
        scores = read(output / 'scores.json')
        section, key_prefix = ('type_task', '') if condition == 'GT' else ('e2e_task', 'CDT|')
        initial_score = scores[section][key_prefix + 'TextMatchingInitial']
        archived = read(ROOT / 'output/v3/bench/common/scores.json')[section][key_prefix + 'TextMatching']
        assert initial_score['confusion_matrix'] == archived['confusion_matrix'], 'Dictionary control differs'
        for result in (initial_score, scores[section][key_prefix + 'EvidenceAgent']):
            assert result['n_drawings'] == 140 and result['aggregate']['n_gt'] == 6383
        control = {'confusion_matrix_identical': True, 'n_drawings': 140, 'aggregate': initial_score['aggregate']}
        write(output / 'initial_control_check.json', control)
        for rel, digest in {**code_hashes, **inputs, **manifest['identity']['scoring_only_sha256']}.items():
            assert sha(ROOT / rel) == digest, f'Input changed during experiment: {rel}'
        manifest.update(status='completed', scores_sha256=sha(output / 'scores.json'),
                        initial_control_check={'sha256': sha(output / 'initial_control_check.json'),
                                               'confusion_matrix_identical': True},
                        completed_at=datetime.datetime.now(datetime.timezone.utc).isoformat())
        write(output / 'manifest.json', manifest)
        print(json.dumps({'condition': condition, 'aggregate': scores[section][key_prefix + 'EvidenceAgent']['aggregate']}, ensure_ascii=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=ROOT / 'output/v3/bench/agent_search/iteration_02')
    parser.add_argument('--output', type=Path, default=ROOT / 'output/v3/bench/agent_search/iteration_03')
    parser.add_argument('--conditions', nargs='+', choices=('GT', 'CDT'), default=['GT', 'CDT'])
    run(parser.parse_args())
