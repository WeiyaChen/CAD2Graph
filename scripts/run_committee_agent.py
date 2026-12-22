"""Run frozen-geometry evidence-agent iterations with resumable audited outputs.

Initial decisions are frozen normalized iteration-two LLM predictions. An
out-of-fold SAGE-E expert proposes alternatives only for unlocked disagreement
rooms. All initial scores and expert fold provenance are verified before calls.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import copy
from dataclasses import asdict
import datetime
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault('CAD2GRAPH_CONFIG', str(ROOT / 'src/config/settings_v3.yaml'))
os.environ['CAD2GRAPH_BENCH_STRICT'] = '1'

import httpx
from openai import OpenAI
from src.config.config import settings
from src.enricher.semantic_enricher import SemanticEnricher
from src.enricher.enricher_pipeline import GraphEnrichmentPipeline
from src.io.svg_loader import load_svg
from src.io.svg_parser import parse_svg_texts
from src.spatial.domain import SpaceTypePrediction, TextAnnotation, SOURCE_LLM_INFERENCE
from src.spatial.classifiers.text_matching import TextMatchingClassifier
from src.spatial.classifiers.committee_agent import CommitteeEvidenceAgent
from scripts import evaluate_benchmark as evaluator
from src.spatial.sagee.labels import LabelSpace, fold_label


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')
    temporary.replace(path)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def types(node):
    value = node.get('@type', [])
    return [value] if isinstance(value, str) else value


def spaces(graph):
    return {node['@id']: node for node in graph['@graph'] if 'bot:Space' in types(node)}


def labels(node):
    return [label.removeprefix('bldg:') for label in types(node) if label.startswith('bldg:')]


def geometry(graph):
    return {key: node.get('geo:asWKT') for key, node in spaces(graph).items()}


def adjacency(graph):
    return {key: sorted(ref.get('@id') if isinstance(ref, dict) else ref
                        for ref in node.get('bot:adjacentZone', []))
            for key, node in spaces(graph).items()}


def run(args):
    if os.environ.get('PYTHONHASHSEED') != '0':
        raise ValueError('Launch with PYTHONHASHSEED=0 to keep initial text ordering reproducible')
    source = ROOT / 'output/v3/bench/common'
    source /= ('type_TextMatching' if args.condition == 'GT' else 'e2e_CDT_TextMatching')
    previous = ROOT / 'output/v3/bench/agent_search/iteration_02' / args.condition / 'normalized'
    expert_dir = ROOT / 'output/v3/bench/common' / ('type_SAGEE' if args.condition == 'GT' else 'e2e_CDT_SAGEE')
    previous_predictions = previous / ('type_EvidenceAgent' if args.condition == 'GT' else 'e2e_CDT_EvidenceAgent')
    output = (ROOT / 'output/v3/bench/agent_search' / f'iteration_{args.iteration:02d}'
              / args.condition)
    prediction_dir = output / ('type_EvidenceAgent' if args.condition == 'GT'
                               else 'e2e_CDT_EvidenceAgent')
    initial_dir = output / ('type_LLMMultiStageInitial' if args.condition == 'GT'
                            else 'e2e_CDT_LLMMultiStageInitial')
    files = sorted(source.glob('*_raw.jsonld'))
    assert len(files) == 140, len(files)
    code_paths = [Path(__file__), ROOT / 'src/spatial/classifiers/committee_agent.py',
                  ROOT / 'src/spatial/classifiers/evidence_agent.py',
                  ROOT / 'src/spatial/classifiers/evidence_agent_v2.py',
                  ROOT / 'src/spatial/classifiers/evidence_tools.py',
                  ROOT / 'src/spatial/classifiers/text_matching.py',
                  ROOT / 'src/spatial/classifiers/matching.py',
                  ROOT / 'src/spatial/classifiers/normalizers.py',
                  ROOT / 'src/spatial/classifiers/prompts.py',
                  ROOT / 'prompt/prompt_config_v2.txt', ROOT / 'src/config/settings_v3.yaml',
                  ROOT / 'src/enricher/semantic_enricher.py',
                  ROOT / 'src/enricher/enricher_pipeline.py',
                  ROOT / 'src/enricher/geometry_enricher.py',
                  ROOT / 'src/enricher/topology_enricher.py',
                  ROOT / 'scripts/evaluate_benchmark.py', ROOT / 'src/experiment/bench_metrics.py']
    identity = {'model': args.model, 'condition': args.condition, 'variant': 'disagreement_committee',
                'pythonhashseed': '0',
                'css_enabled': False, 'n_drawings': 140,
                'initial_method': 'V2NormalizedLLM',
                'expert_method': 'out_of_fold_SAGEE',
                'locked_method': 'DictionaryTextMatching',
                'code_sha256': {p.relative_to(ROOT).as_posix(): sha(p) for p in code_paths}}
    source_hashes = {}
    for path in files:
        key = path.name.removesuffix('_raw.jsonld')
        paths = [path, ROOT / 'input_data/v3/svg' / (key + '.svg'),
                 previous / 'faithfulness_audit' / (key + '.json'),
                 previous_predictions / (key + '.jsonld'),
                 expert_dir / (key + '.jsonld'), expert_dir / (key + '_provenance.json')]
        for p in paths:
            source_hashes[p.relative_to(ROOT).as_posix()] = sha(p)
    for p in [previous / 'scores.json', previous / 'manifest.json',
              ROOT / 'data/v3/cad2graph_sagee_gtc.labels.json',
              *sorted((ROOT / 'data/v3/holdout_gtc').glob('*'))]:
        if p.is_file():
            source_hashes[p.relative_to(ROOT).as_posix()] = sha(p)
    identity['source_sha256'] = source_hashes
    evaluator.validate_sagee_provenance(
        {'name': expert_dir.name, 'dir': str(expert_dir)}, str(ROOT / 'output/v3/gt'),
        str(ROOT / 'data/v3/cad2graph_sagee_gtc.labels.json'), ('sample',), str(ROOT),
        ROOT / 'data/v3/holdout_gtc')
    identity['expert_provenance_verified'] = True
    manifest_path = output / 'manifest.json'
    if manifest_path.exists():
        manifest = read(manifest_path)
        if manifest['identity'] != identity:
            raise ValueError('Resume identity changed: do not mix code/config/input versions')
    else:
        manifest = {'identity': identity, 'created_at': datetime.datetime.now(datetime.timezone.utc).isoformat(),
                    'status': 'running', 'completed': {}, 'errors': {}}
        write(manifest_path, manifest)
        for path in code_paths:
            target = output / 'code_snapshot' / path.relative_to(ROOT)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(path.read_bytes())
    # Reconstruct frozen V2 predictions; expert candidates never include GT.
    initial_by_key, experts_by_key, locks_by_key, disagreements_by_key = {}, {}, {}, {}
    label_space = LabelSpace.load(str(ROOT / "data/v3/cad2graph_sagee_gtc.labels.json"))
    for path in files:
        key = path.name.removesuffix('_raw.jsonld')
        raw = read(path)
        assert not any(labels(node) for node in spaces(raw).values())
        svg = ROOT / 'input_data/v3/svg' / (key + '.svg')
        tree, _ = load_svg(str(svg))
        texts = [{'text': row['text'], 'point': row['coords']} for row in parse_svg_texts(tree)]
        engine = SemanticEnricher(raw, texts)
        text_predictions = TextMatchingClassifier().classify(contours=engine._build_contours(),
                    texts=engine._build_texts(), components=engine._build_components())
        locked = {item.contour_id for item in text_predictions if item.types}
        text_types = {rid: [] for rid in spaces(raw)}
        for item in text_predictions:
            text_types[item.contour_id].extend(v for v in item.types if v not in text_types[item.contour_id])
        initial_types = copy.deepcopy(text_types)
        audit = read(previous / 'faithfulness_audit' / (key + '.json'))
        assert not audit.get('protocol_failure'), 'V2 protocol failure needs explicit handling'
        for row in audit['reviews']:
            initial_types[row['room_id']] = row['effective_types']
        old_final = read(previous_predictions / (key + '.jsonld'))
        expert_graph = read(expert_dir / (key + '.jsonld'))
        assert geometry(old_final) == geometry(raw) == geometry(expert_graph)
        first = lambda values: fold_label(values[0], label_space.folding) if values else None
        for rid in initial_types:
            assert first(initial_types[rid]) == first(labels(spaces(old_final)[rid])), 'V2 initial reconstruction differs'
            if rid in locked:
                assert first(initial_types[rid]) == first(text_types[rid]), 'V2 changed a dictionary-locked first label'
        initial = [SpaceTypePrediction(rid, values, source=SOURCE_LLM_INFERENCE)
                   for rid, values in initial_types.items()]
        expert = [SpaceTypePrediction(rid, labels(node), source=SOURCE_LLM_INFERENCE)
                  for rid, node in spaces(expert_graph).items()]
        disagreements = {p.contour_id for p in expert if p.contour_id not in locked and
                         first(p.types) != first(initial_types[p.contour_id])}
        initial_by_key[key] = initial
        experts_by_key[key], locks_by_key[key], disagreements_by_key[key] = expert, locked, disagreements
        write(output / 'traces' / key / 'expert_predictions.json', [asdict(p) for p in expert])
        write(output / 'traces' / key / 'routing.json', {'locked_ids': sorted(locked),
              'disagreement_ids': sorted(disagreements), 'source': 'first folded class, no GT labels'})
        initial_path = output / 'traces' / key / 'initial_predictions.json'
        serialized = json.loads(json.dumps([asdict(p) for p in initial]))
        if initial_path.exists():
            assert read(initial_path) == serialized, 'Deterministic initial predictions changed'
        else:
            write(initial_path, serialized)
        graph = copy.deepcopy(raw)
        SemanticEnricher(graph, [])._apply_predictions(initial)
        graph = GraphEnrichmentPipeline(graph, []).run_post_acd(acd_mode='off')
        assert geometry(graph) == geometry(raw) and adjacency(graph) == adjacency(raw)
        write(initial_dir / (key + '.jsonld'), graph)
        write(initial_dir / path.name, raw)
    label_space = LabelSpace.load(str(ROOT / 'data/v3/cad2graph_sagee_gtc.labels.json'))
    control = evaluator.evaluate_type({'dir': str(initial_dir)}, str(ROOT / 'output/v3/gt'),
                                      sorted(evaluator.bm.drawing_key(str(p)) for p in files),
                                      label_space, 0.3)
    archive = read(previous / 'scores.json')
    expected = (archive['type_task']['EvidenceAgent'] if args.condition == 'GT'
                else archive['e2e_task']['CDT|EvidenceAgent'])
    assert control['confusion_matrix'] == expected['confusion_matrix'], 'V2 initial control confusion matrix differs'
    assert control['n_drawings'] == 140 and control['aggregate']['n_gt'] == 6383
    write(output / 'initial_control_check.json', {'confusion_matrix_identical': True,
          'aggregate': control['aggregate'], 'n_drawings': 140})
    manifest['initial_control_check'] = {'confusion_matrix_identical': True,
        'sha256': sha(output / 'initial_control_check.json')}
    write(manifest_path, manifest)
    print(f'{args.condition} V2 initial baseline verified on all 140 drawings', flush=True)
    selected = files[:args.limit] if args.limit else files
    jobs = []
    for path in selected:
        key = path.name.removesuffix('_raw.jsonld')
        if key in manifest['completed']:
            item = manifest['completed'][key]
            for name, digest in item['output_sha256'].items():
                assert sha(output / name) == digest, name
        else:
            jobs.append(path)

    def process(path):
        key = path.name.removesuffix('_raw.jsonld')
        trace = output / 'traces' / key
        trace.mkdir(parents=True, exist_ok=True)
        raw = read(path)
        assert not any(labels(node) for node in spaces(raw).values()), 'Raw input contains room classes'
        svg = ROOT / 'input_data/v3/svg' / (key + '.svg')
        tree, _ = load_svg(str(svg))
        texts = [{'text': row['text'], 'point': row['coords']} for row in parse_svg_texts(tree)]
        engine = SemanticEnricher(raw, texts)
        inputs = {'contours': engine._build_contours(), 'texts': engine._build_texts(),
                  'components': engine._build_components()}
        client = OpenAI(api_key=settings.llm_api_key, base_url=settings.llm_base_url,
                        http_client=httpx.Client(trust_env=False), timeout=90, max_retries=2)
        initial = initial_by_key[key]
        initial_path = trace / 'initial_predictions.json'
        initial_final_path = initial_dir / (key + '.jsonld')
        initial_raw_path = initial_dir / path.name
        try:
            review = CommitteeEvidenceAgent(client=client, model=args.model)
            revised = review.review(**inputs, initial_predictions=initial,
                       expert_predictions=experts_by_key[key], locked_ids=locks_by_key[key], trace_dir=trace)
            original = {p.contour_id: p.types for p in initial}
            for rid in original:
                if rid not in disagreements_by_key[key]:
                    assert revised[rid] == original[rid], 'Committee changed locked or agreeing room'
        finally:
            client.close()
        assert set(revised) == set(spaces(raw)), 'Review must return every room ID'
        predictions = [SpaceTypePrediction(room_id, room_labels, source=SOURCE_LLM_INFERENCE)
                       for room_id, room_labels in revised.items()]
        graph = copy.deepcopy(raw)
        SemanticEnricher(graph, [])._apply_predictions(predictions)
        final = GraphEnrichmentPipeline(graph, []).run_post_acd(acd_mode='off')
        assert geometry(final) == geometry(raw), 'Agent changed geometry'
        assert adjacency(final) == adjacency(raw), 'Agent changed adjacency'
        final_path = prediction_dir / (key + '.jsonld')
        raw_path = prediction_dir / path.name
        write(final_path, final)
        write(raw_path, raw)
        initial_types = {}
        for item in initial:
            initial_types.setdefault(item.contour_id, []).extend(item.types)
        changed = [room_id for room_id in revised
                   if revised[room_id][:1] != initial_types.get(room_id, [])[:1]]
        result = {'n_spaces': len(revised), 'changed_first_labels': changed,
                  'output_sha256': {p.relative_to(output).as_posix(): sha(p)
                                    for p in (final_path, raw_path, initial_path,
                                              initial_final_path, initial_raw_path,
                                              trace / 'expert_predictions.json', trace / 'routing.json')}}
        write(trace / 'completed.json', result)
        return key, result

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(process, path): path for path in jobs}
        for future in as_completed(futures):
            path = futures[future]
            key = path.name.removesuffix('_raw.jsonld')
            try:
                key, result = future.result()
                manifest['completed'][key] = result
                manifest['errors'].pop(key, None)
                print(f'{args.condition} completed {len(manifest["completed"])}/140; {key}', flush=True)
            except Exception as exc:
                # Do not serialize exception strings that may contain provider credentials.
                manifest['errors'][key] = {'type': type(exc).__name__,
                                            'status_code': getattr(exc, 'status_code', None)}
                if type(exc) in (ValueError, AssertionError, KeyError, FileNotFoundError):
                    manifest['errors'][key]['detail'] = str(exc)[:500]
                print(f'{args.condition} failed {key}: {type(exc).__name__}', flush=True)
            write(manifest_path, manifest)
    if manifest['errors']:
        manifest['status'] = 'failed'
        write(manifest_path, manifest)
        raise RuntimeError(f'{len(manifest["errors"])} drawings failed; inspect local traces and resume')
    if len(manifest['completed']) != 140:
        manifest['status'] = 'smoke_complete'
        write(manifest_path, manifest)
        print('Smoke complete; resume without --limit for full evaluation', flush=True)
        return
    for relative, digest in {**identity['code_sha256'], **identity['source_sha256']}.items():
        assert sha(ROOT / relative) == digest, f'Source changed during run: {relative}'
    command = [sys.executable, str(ROOT / 'scripts/evaluate_benchmark.py'), '--bench-dir', str(output),
               '--gt-dir', str(ROOT / 'output/v3/gt'),
               '--label-space-from', str(ROOT / 'data/v3/cad2graph_sagee_gtc.labels.json'),
               '--out-json', str(output / 'scores.json')]
    with (output / 'evaluation.log').open('w', encoding='utf-8') as log:
        subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)
    scores = read(output / 'scores.json')
    result = (scores['type_task']['EvidenceAgent'] if args.condition == 'GT'
              else scores['e2e_task']['CDT|EvidenceAgent'])
    assert result['n_drawings'] == 140 and result['aggregate']['n_gt'] == 6383
    manifest.update(status='completed', scores_sha256=sha(output / 'scores.json'),
                    completed_at=datetime.datetime.now(datetime.timezone.utc).isoformat())
    write(manifest_path, manifest)
    print(json.dumps(result['aggregate'], ensure_ascii=False), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--iteration', type=int, choices=range(3, 11), default=3)
    parser.add_argument('--condition', choices=('GT', 'CDT'), default='GT')
    parser.add_argument('--model', default='DeepSeek-V4-Flash-0731')
    parser.add_argument('--workers', type=int, default=6)
    parser.add_argument('--limit', type=int, default=0)
    run(parser.parse_args())
