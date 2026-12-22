"""Replay saved V2 responses with one uniform protocol normalization.

Default is read-only validation. Supply a NEW --output directory to materialize
raw/final graphs and audits; this script never calls APIs or reads GT labels.
The latest saved repair response is always preferred, independent of scores.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault('CAD2GRAPH_CONFIG', str(ROOT / 'src/config/settings_v3.yaml'))
from scripts.candidates.evidence_response_normalization import normalize_review


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')


def get_types(node):
    value = node.get('@type', [])
    return [value] if isinstance(value, str) else value


def spaces(graph):
    return {n['@id']: n for n in graph['@graph'] if 'bot:Space' in get_types(n)}


def geometry(graph):
    return {rid: n.get('geo:asWKT') for rid, n in spaces(graph).items()}


def adjacency(graph):
    return {rid: sorted(ref.get('@id') if isinstance(ref, dict) else ref
                        for ref in n.get('bot:adjacentZone', [])) for rid, n in spaces(graph).items()}


def replay(args):
    if args.materialize and args.output:
        raise ValueError('Choose --materialize or --output, not both')
    if args.output:
        if args.output.exists():
            raise FileExistsError('Use a new output directory; original outputs remain intact')
        args.output.mkdir(parents=True)
    records = {}
    for condition in args.conditions:
        directory = args.input / condition
        destination = (directory / 'normalized' if args.materialize else
                       args.output / condition if args.output else None)
        if destination:
            if destination.exists():
                raise FileExistsError('Preserve existing normalized results before rerunning')
            destination.mkdir(parents=True)
        manifest = read(directory / 'manifest.json')
        source = ROOT / 'output/v3/bench/common' / ('type_TextMatching' if condition == 'GT' else 'e2e_CDT_TextMatching')
        files = sorted(source.glob('*_raw.jsonld'))
        assert len(files) == 140
        counts = {'drawings': 0, 'failed': 0, 'reviews': 0, 'normalized_assignments': 0,
                  'unseen_reference_reviews': 0, 'empty_reference_reviews': 0,
                  'cross_room_reference_reviews': 0, 'ungrounded_reviews': 0}
        failures, provenance = {}, {}
        for raw_path in files:
            key = raw_path.name.removesuffix('_raw.jsonld')
            trace = directory / 'traces' / key
            used = [raw_path, trace / 'initial_predictions.json', trace / '01_query_request.json']
            try:
                expected_raw = manifest['identity']['source_sha256'][raw_path.relative_to(ROOT).as_posix()]
                assert sha(raw_path) == expected_raw, 'Raw source changed'
                raw = read(raw_path)
                initial = {rid: [] for rid in spaces(raw)}
                for item in read(trace / 'initial_predictions.json'):
                    initial[item['contour_id']].extend(v for v in item['types'] if v not in initial[item['contour_id']])
                request = read(trace / '01_query_request.json')
                summary = json.loads(request['messages'][1]['content'].split('全图摘要：', 1)[1])
                tool_path = trace / '02_tool_results.json'
                if tool_path.exists():
                    tools = read(tool_path)
                    used.append(tool_path)
                else:
                    plan_path = trace / '01_query_repair_response.json'
                    if not plan_path.exists():
                        plan_path = trace / '01_query_response.json'
                    plan = json.loads(read(plan_path)['choices'][0]['message']['content'])
                    if plan.get('queries') != []:
                        raise FileNotFoundError('Nonempty query plan has no saved tool results')
                    used.append(plan_path)
                    tools = []
                response_path = trace / '03_review_repair_response.json'
                if not response_path.exists():
                    response_path = trace / '03_review_response.json'
                if tools:
                    used.append(response_path)
                    response = read(response_path)
                    assert response['choices'][0]['finish_reason'] != 'length', 'Truncated response'
                    answer = json.loads(response['choices'][0]['message']['content'])
                else:
                    answer = None
                revised, audit = normalize_review(initial, summary, tools, answer)
                audit['selected_response'] = response_path.name if tools else None
                audit['source_sha256'] = {p.relative_to(ROOT).as_posix(): sha(p) for p in used}
                provenance[key] = audit['source_sha256']
                counts['drawings'] += 1
                counts['reviews'] += len(audit['reviews'])
                counts['normalized_assignments'] += sum(e['event'] == 'unlabelled_keep_normalized_to_assignment' for e in audit['normalization_events'])
                for row in audit['reviews']:
                    counts['unseen_reference_reviews'] += bool(row['unseen_references'])
                    counts['empty_reference_reviews'] += bool(row['empty_references'])
                    counts['cross_room_reference_reviews'] += bool(row['cross_room_references'])
                    counts['ungrounded_reviews'] += not row['grounded']
                if destination:
                    from src.enricher.semantic_enricher import SemanticEnricher
                    from src.enricher.enricher_pipeline import GraphEnrichmentPipeline
                    from src.spatial.domain import SpaceTypePrediction, SOURCE_LLM_INFERENCE
                    graph = copy.deepcopy(raw)
                    predictions = [SpaceTypePrediction(rid, labels, source=SOURCE_LLM_INFERENCE) for rid, labels in revised.items()]
                    SemanticEnricher(graph, [])._apply_predictions(predictions)
                    final = GraphEnrichmentPipeline(graph, []).run_post_acd(acd_mode='off')
                    assert geometry(final) == geometry(raw) and adjacency(final) == adjacency(raw)
                    run = destination / ('type_EvidenceAgent' if condition == 'GT' else 'e2e_CDT_EvidenceAgent')
                    write(run / (key + '.jsonld'), final)
                    write(run / raw_path.name, raw)
                    write(destination / 'faithfulness_audit' / (key + '.json'), audit)
            except (ValueError, AssertionError, KeyError, FileNotFoundError, TypeError) as exc:
                counts['failed'] += 1
                failures[key] = {'type': type(exc).__name__, 'detail': str(exc)[:500]}
                if destination:
                    # A protocol-invalid drawing receives no category predictions;
                    # retain its frozen raw geometry and all GT evaluation cases.
                    raw = read(raw_path)
                    assert not any(any(t.startswith('bldg:') for t in get_types(n)) for n in spaces(raw).values())
                    run = destination / ('type_EvidenceAgent' if condition == 'GT' else 'e2e_CDT_EvidenceAgent')
                    write(run / (key + '.jsonld'), raw)
                    write(run / raw_path.name, raw)
                    write(destination / 'faithfulness_audit' / (key + '.json'),
                          {'protocol_failure': failures[key], 'prediction_policy': 'no_category_predictions',
                           'raw_sha256': sha(raw_path)})
        records[condition] = {'counts': counts, 'failures': failures, 'source_sha256': provenance}
        print(json.dumps({condition: {'counts': counts, 'failures': failures}}, ensure_ascii=False))
        if destination:
            command = [sys.executable, str(ROOT / 'scripts/evaluate_benchmark.py'),
                       '--bench-dir', str(destination), '--gt-dir', str(ROOT / 'output/v3/gt'),
                       '--label-space-from', str(ROOT / 'data/v3/cad2graph_sagee_gtc.labels.json'),
                       '--out-json', str(destination / 'scores.json')]
            with (destination / 'evaluation.log').open('w', encoding='utf-8') as log:
                subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)
            scores = read(destination / 'scores.json')
            result = (scores['type_task']['EvidenceAgent'] if condition == 'GT' else
                      scores['e2e_task']['CDT|EvidenceAgent'])
            assert result['n_drawings'] == 140 and result['aggregate']['n_gt'] == 6383
            report = {'status': 'completed' if not failures else 'completed_with_protocol_failures',
                      'iteration': 2, 'condition': condition, 'n_drawings': 140,
                      'css_enabled': False, 'api_calls_added': 0,
                      'protocol': 'Use latest saved repair response if present; uniform action normalization; citation audit separate from classification',
                      'failure_policy': 'No category predictions for structurally invalid drawing; frozen geometry retained',
                      'source_manifest_sha256': sha(directory / 'manifest.json'),
                      'source_manifest_path': str(directory / 'manifest.json'),
                      'normalizer_sha256': sha(ROOT / 'scripts/candidates/evidence_response_normalization.py'),
                      'replay_script_sha256': sha(Path(__file__)),
                      'scores_sha256': sha(destination / 'scores.json'), **records[condition]}
            write(destination / 'manifest.json', report)
            print(json.dumps({'condition': condition, 'accuracy': result['aggregate']['accuracy'],
                              'macro_f1': result['aggregate']['macro_f1']}, ensure_ascii=False))
    if args.output:
        records['script_sha256'] = sha(Path(__file__))
        records['normalizer_sha256'] = sha(ROOT / 'scripts/candidates/evidence_response_normalization.py')
        records['policy'] = 'Uniform final-saved-response normalization; no API calls; no GT labels; citations audited separately'
        write(args.output / 'replay_audit.json', records)
    if not (args.output or args.materialize) and any(row['counts']['failed'] for key, row in records.items() if key in ('GT', 'CDT')):
        raise SystemExit(1)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, default=ROOT / 'output/v3/bench/agent_search/iteration_02')
    parser.add_argument('--conditions', nargs='+', choices=('GT', 'CDT'), default=['GT', 'CDT'])
    parser.add_argument('--output', type=Path, help='New independent destination; omit for read-only validation')
    parser.add_argument('--materialize', action='store_true', help='Write each condition/normalized and score all 140 drawings')
    replay(parser.parse_args())
