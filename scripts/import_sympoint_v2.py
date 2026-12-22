"""Import verified predictions bound to the exact v2 SVG hashes and primitive counts."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import pickle
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
VERSION = os.environ.get('CAD2GRAPH_DATASET_VERSION', 'v2')
if VERSION not in {'v2', 'v3'}:
    raise RuntimeError(f'Unsupported CAD2GRAPH_DATASET_VERSION: {VERSION}')


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--work-dir', required=True, type=Path)
    args = ap.parse_args()
    work = args.work_dir
    record = json.loads((work / 'provenance.json').read_text(encoding='utf-8'))
    if not record.get('status', '').startswith('inference_complete'):
        ap.error('Inference did not complete successfully')
    from src.io.svg_loader import load_svg
    if record.get('dataset') != VERSION:
        ap.error(f'Prediction provenance is for {record.get("dataset")!r}, expected {VERSION!r}')
    destination = ROOT / f'input_data/{VERSION}/pickle'
    checked = []
    for name, expected in record['svg_sha256'].items():
        svg = ROOT / f'input_data/{VERSION}/svg' / name
        if svg.parent.name != 'svg' or svg.name != name or digest(svg) != expected:
            raise ValueError('Input SVG does not match prediction provenance: ' + name)
        _, primitives = load_svg(str(svg))
        prediction = work / 'results/pickle' / (svg.stem + '.pkl')
        if digest(prediction) != record['predictions_sha256'][prediction.name]:
            raise ValueError('Prediction hash mismatch: ' + name)
        with prediction.open('rb') as stream:
            instances = pickle.load(stream)
        if any(len(instance['masks']) != len(primitives) for instance in instances):
            raise ValueError('Prediction mask/primitive count mismatch: ' + name)
        target = destination / prediction.name
        if target.exists() and digest(target) != digest(prediction):
            raise FileExistsError('Different prediction already exists: ' + str(target))
        checked.append((prediction, target, name, expected, len(primitives)))
    # Validate the whole batch before copying any prediction.
    destination.mkdir(parents=True, exist_ok=True)
    for prediction, target, name, svg_sha, n in checked:
        shutil.copy2(prediction, target)
        sidecar = {'dataset': VERSION, 'svg_name': name, 'svg_sha256': svg_sha,
                   'primitive_count': n, 'prediction_sha256': digest(target),
                   'checkpoint_sha256': record['checkpoint_sha256'],
                   'code_sha256': record['code_sha256'], 'source_provenance': str(work / 'provenance.json')}
        target.with_suffix('.provenance.json').write_text(
            json.dumps(sidecar, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f'Imported {len(checked)} predictions with exact SVG hash and mask-length checks.')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
