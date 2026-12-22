"""Versioned dataset preparation using the existing converters and GT builder.

Run preflight first. Smoke outputs are isolated and never constitute a benchmark.
External instance predictions must be regenerated against the exact v2 SVGs.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[1]
VERSION = os.environ.get('CAD2GRAPH_DATASET_VERSION', 'v2').strip().lower()
if VERSION not in {'v2', 'v3'}:
    raise RuntimeError('Unsupported dataset version: ' + VERSION)
DATASET = ROOT.parent / '03_数据' / ('cad_dataset_' + VERSION)
PROFILE = ROOT / 'src/config' / ('settings_' + VERSION + '.yaml')
OUTPUT = ROOT / 'output' / VERSION


def gt_source_path(row):
    return row.get('annotated_path') or row['gt_path']


def gt_sha(row):
    return row.get('annotated_sha256') or row['gt_sha256']


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf-8')


def preflight(rows):
    from src.config.config import settings
    from src.config.gt_constants import LAYER_SEMANTIC_MAP
    from src.spatial.sagee.labels import folding_for

    failures, missing_predictions = [], []
    for row in rows:
        paths = ((DATASET / row['raw_path'], row['raw_sha256']),
                 (DATASET / gt_source_path(row), gt_sha(row)))
        for path, expected_hash in paths:
            if not path.is_file() or sha256(path) != expected_hash:
                failures.append(str(path))
        key = row['drawing_id']
        # Existing v1 cache is deliberately outside this search path.
        if not any((settings.pickle_dir / name).is_file()
                   for name in (key + '.pkl', key + '_s2.pkl')):
            missing_predictions.append(key)
    if VERSION == 'v2':
        inventory = json.loads((DATASET / 'metadata/layer_semantics.json').read_text(encoding='utf-8'))
        expected = dict(inventory['current_code'])
        expected.update({key: value['semantic'] for key, value in inventory['dataset_additions'].items()})
    else:
        manifest = json.loads((DATASET / 'metadata/manifest.json').read_text(encoding='utf-8'))
        expected = manifest.get('policy', {}).get('runtime_layer_aliases', {})
    unknown = sorted(key for key in expected if key not in LAYER_SEMANTIC_MAP)
    review_pending = sum(
        (r.get('acceptance') != 'accepted') if VERSION == 'v2'
        else not str(r.get('review_status', '')).startswith('accepted')
        for r in rows
    )
    report = {
        'dataset': VERSION, 'candidate_pairs': len(rows),
        'unique_ids': len({r['drawing_id'] for r in rows}),
        'hash_failures': failures, 'unmapped_known_gt_layers': unknown,
        'missing_instance_predictions': missing_predictions,
        'instance_prediction_note': 'Existence only; SVG provenance and primitive indices still require validation.',
        'quality_review_pending': review_pending,
        'split_defined': all(bool(r.get('split', '')) for r in rows),
        'evaluation_folding': folding_for('CORE'),
        'v1_cache_reused': False,
        'ready_for_formal_experiments': False,
    }
    path = OUTPUT / 'preflight.json'
    write_json(path, report)
    print(json.dumps({k: v for k, v in report.items() if k not in ('missing_instance_predictions', 'evaluation_folding')}, ensure_ascii=False, indent=2))
    print(f'Missing instance predictions: {len(missing_predictions)}/{len(rows)}')
    print(f'Report: {path}')
    return int(bool(failures or unknown or len(rows) != 140 or report['unique_ids'] != 140))


def smoke(rows, keys):
    import yaml
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    destination = OUTPUT / 'smoke' / stamp
    destination.mkdir(parents=True)
    cfg = yaml.safe_load(PROFILE.read_text(encoding='utf-8'))
    cfg['input_data']['svg'] = str(destination / 'svg')
    cfg['output'] = {key: str(destination / key) for key in cfg['output']}
    cfg['runtime']['jsonld_dir'] = cfg['output']['jsonld']
    config_path = destination / 'settings.yaml'
    config_path.write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False), encoding='utf-8')
    # Select config before any CAD2Graph module imports its settings singleton.
    os.environ['CAD2GRAPH_CONFIG'] = str(config_path)
    from src.config.config import settings
    from src.io.dxf_to_svg import convert_dxf_to_svg
    from src.experiment.ground_truth_creator import build_graph_from_dxf
    for path in [settings.svg_dir, *[Path(p) for p in cfg['output'].values()]]:
        path.mkdir(parents=True, exist_ok=True)
    selected = {r['drawing_id']: r for r in rows}
    results = []
    for key in keys:
        row = selected[key]
        result = {'drawing_id': key, 'quality_flags': row['quality_flags']}
        start = time.monotonic()
        try:
            svg = settings.svg_dir / (key + '.svg')
            convert_dxf_to_svg(str(DATASET / row['raw_path']), str(svg))
            result['svg_sha256'] = sha256(svg)
            result['gt_status'] = build_graph_from_dxf(str(DATASET / gt_source_path(row)))
            gt_path = settings.gt_dir / (key + '_gt.jsonld')
            if result['gt_status'] != 'OK' or not gt_path.is_file():
                raise RuntimeError('GT builder did not produce a successful output')
            from src.experiment.bench_metrics import load_gt
            _, polygons, labels = load_gt(str(gt_path))
            result['gt_spaces'] = len(polygons)
            result['gt_labels'] = sorted(set(labels))
            result['gt_sha256'] = sha256(gt_path)
            result['status'] = 'preparation_passed' if polygons else 'empty_gt'
            result['pipeline_status'] = 'blocked_pending_v2_instance_predictions_and_provenance'
        except Exception as exc:
            import traceback
            traceback.print_exc()
            result.update(status='failed', error=str(exc))
        result['seconds'] = round(time.monotonic() - start, 2)
        results.append(result)
        write_json(destination / 'results.json', {'scope': 'Preparation smoke only; no formal scores or API calls', 'samples': results})
    print(f'Smoke report: {destination / "results.json"}')
    return int(any(r['status'] != 'preparation_passed' for r in results))


def convert_all(rows):
    from src.config.config import settings
    from src.io.dxf_to_svg import convert_dxf_to_svg
    from src.io.svg_loader import load_svg
    settings.svg_dir.mkdir(parents=True, exist_ok=True)
    records = []
    for row in rows:
        key = row['drawing_id']
        raw = DATASET / row['raw_path']
        if sha256(raw) != row['raw_sha256']:
            raise RuntimeError(f'Source changed; review manifest before conversion: {raw}')
        svg = settings.svg_dir / (key + '.svg')
        record = {'drawing_id': key, 'raw_sha256': row['raw_sha256']}
        try:
            convert_dxf_to_svg(str(raw), str(svg))
            _, primitives = load_svg(str(svg))
            record.update(status='converted', svg_sha256=sha256(svg), primitive_count=len(primitives))
        except Exception as exc:
            record.update(status='failed', error=str(exc))
        records.append(record)
        write_json(OUTPUT / 'svg_manifest.json', {'dataset': VERSION, 'drawings': records})
        print(f'{len(records)}/{len(rows)} {key}: {record["status"]}', flush=True)
    return int(any(r['status'] != 'converted' for r in records))


def generate_gt(rows):
    from src.config.config import settings
    from src.experiment.ground_truth_creator import build_graph_from_dxf
    from src.experiment.bench_metrics import load_gt
    manifest_path = OUTPUT / 'gt_manifest.json'
    existing = json.loads(manifest_path.read_text(encoding='utf-8'))['drawings'] if manifest_path.exists() else []
    results = {r['drawing_id']: r for r in existing}
    for row in rows:
        key = row['drawing_id']
        annotated = DATASET / gt_source_path(row)
        if sha256(annotated) != gt_sha(row):
            raise RuntimeError('Annotated source changed: ' + str(annotated))
        record = {'drawing_id': key, 'annotated_sha256': gt_sha(row),
                  'quality_flags': row['quality_flags']}
        start = time.monotonic()
        try:
            status = build_graph_from_dxf(str(annotated))
            path = settings.gt_dir / (key + '_gt.jsonld')
            if status != 'OK' or not path.is_file():
                raise RuntimeError('GT builder status: ' + str(status))
            _, polygons, labels = load_gt(str(path))
            record.update(status='generated', readable_spaces=len(polygons),
                          original_room_candidates=int(row['room_count']),
                          labels=sorted(set(labels)), gt_sha256=sha256(path))
        except Exception as exc:
            import traceback
            traceback.print_exc()
            record.update(status='failed', error=str(exc))
        record['seconds'] = round(time.monotonic() - start, 2)
        results[key] = record
        write_json(manifest_path, {
            'scope': 'GT builder applied to ' + VERSION + '; annotation quality review remains pending',
            'ready_for_formal_experiments': False, 'drawings': list(results.values())})
        print(f'GT {len(results)}/{len(rows)} {key}: {record["status"]}', flush=True)
    return int(any(r['status'] != 'generated' for r in results.values()))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('step', choices=['preflight', 'smoke', 'svg', 'gt'])
    ap.add_argument('--keys', nargs='+', default=None)
    args = ap.parse_args()
    os.environ['CAD2GRAPH_CONFIG'] = str(PROFILE)
    os.environ['CAD2GRAPH_SKIP_DOTENV'] = '1'
    os.environ['MPLBACKEND'] = 'Agg'
    sys.path.insert(0, str(ROOT))
    with (DATASET / 'metadata/manifest.csv').open(encoding='utf-8-sig', newline='') as stream:
        rows = list(csv.DictReader(stream))
    unknown = set(args.keys or []) - {r['drawing_id'] for r in rows}
    if unknown:
        ap.error(f'Unknown drawing keys: {sorted(unknown)}')
    if args.step == 'preflight':
        return preflight(rows)
    if args.step == 'svg':
        return convert_all(rows)
    if args.step == 'gt':
        return generate_gt([r for r in rows if not args.keys or r['drawing_id'] in args.keys])
    return smoke(rows, args.keys or ['2suite (1)', 'liu_1t2_001', 'peng_1t2_001'])


if __name__ == '__main__':
    raise SystemExit(main())
