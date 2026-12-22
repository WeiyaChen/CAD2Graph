"""Run the existing SymPointV2 preprocess/test chain in a fresh work directory.

Requires the original CUDA environment and compiled pointops extension. No training.
Use --dry-run locally to inspect paths/dependencies without launching inference.
"""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET


VERSION = os.environ.get('CAD2GRAPH_DATASET_VERSION', 'v2')
if VERSION not in {'v2', 'v3'}:
    raise RuntimeError(f'Unsupported CAD2GRAPH_DATASET_VERSION: {VERSION}')


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def remove_dataset_padding(instances, primitive_count):
    """svg3.py pads to 2048 rows; only original SVG indices are consumable."""
    padded_count = max(primitive_count, 2048)
    lengths = [len(instance['masks']) for instance in instances]
    if any(length not in (primitive_count, padded_count) for length in lengths):
        raise ValueError('Unexpected mask length; refusing to realign predictions')
    trimmed = False
    for instance in instances:
        if len(instance['masks']) > primitive_count:
            instance['masks'] = instance['masks'][:primitive_count]
            trimmed = True
    return trimmed


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--sympoint-root', required=True, type=Path)
    ap.add_argument('--svg-dir', required=True, type=Path)
    ap.add_argument('--work-dir', required=True, type=Path, help='Must not already exist')
    ap.add_argument('--checkpoint', type=Path)
    selection = ap.add_mutually_exclusive_group(required=True)
    selection.add_argument('--keys', nargs='+', help='Smoke-test drawing names without .svg')
    selection.add_argument('--all', action='store_true')
    ap.add_argument('--dry-run', action='store_true')
    args = ap.parse_args()
    root, source, work = (Path(os.path.abspath(p)) for p in (args.sympoint_root, args.svg_dir, args.work_dir))
    weight = Path(os.path.abspath(args.checkpoint or root / 'spv2-rep/best.pth'))
    files = sorted(source.glob('*.svg')) if args.all else [source / (k + '.svg') for k in args.keys]
    if not files or any(not p.is_file() or p.parent != source for p in files):
        ap.error('Selected SVG inputs must exist directly inside --svg-dir')
    required = [weight, root / 'spv2-rep/svg_pointT.yaml', root / 'tools/test.py', root / 'parse_svg_v5.py']
    if any(not p.is_file() for p in required):
        ap.error('Checkpoint/config/preprocessor/test.py missing')
    if work.exists():
        ap.error('--work-dir must be a new directory; existing results are preserved')
    if len({p.name for p in files}) != len(files):
        ap.error('Duplicate input keys')
    packages = ['torch', 'yaml', 'mmcv', 'munch', 'svgpathtools', 'sklearn', 'detectron2', 'pointops_cuda']
    missing = [p for p in packages if importlib.util.find_spec(p) is None]
    manifest = {
        'dataset': VERSION, 'weight_status': 'candidate; historical v1 identity not established',
        'checkpoint': str(weight), 'checkpoint_sha256': digest(weight),
        'code_sha256': {str(p.relative_to(root)): digest(p) for p in sorted(root.rglob('*.py'))
                        if not any(part in ('.git', '.ipynb_checkpoints', '__pycache__', 'dataset', 'results')
                                   for part in p.relative_to(root).parts)},
        'svg_sha256': {p.name: digest(p) for p in files},
        'missing_dependencies': missing, 'python': sys.executable,
        'work_dir': str(work), 'n_drawings': len(files),
    }
    if args.dry_run:
        print(json.dumps(manifest, ensure_ascii=False, indent=2))
        return 0
    if missing:
        ap.error('Missing runtime dependencies: ' + ', '.join(missing))
    import torch
    if not torch.cuda.is_available():
        ap.error('Existing inference requires CUDA; no CPU fallback is implemented')
    import yaml
    work.mkdir(parents=True)
    inputs = work / 'input/test'
    inputs.mkdir(parents=True)
    for path in files:
        shutil.copy2(path, inputs / path.name)
    config = yaml.safe_load((root / 'spv2-rep/svg_pointT.yaml').read_text(encoding='utf-8'))
    config['data']['test'].update(data_root=str(work / 'input'), split='test', repeat=1, aug=False)
    config['dataloader']['test'].update(batch_size=1, num_workers=1)
    config_path = work / 'inference.yaml'
    config_path.write_text(yaml.safe_dump(config, sort_keys=False), encoding='utf-8')
    manifest.update(config_sha256=digest(config_path), torch=torch.__version__, cuda=torch.version.cuda)
    manifest_path = work / 'provenance.json'
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8')
    env = dict(os.environ, PYTHONPATH=str(root) + os.pathsep + os.environ.get('PYTHONPATH', ''))
    commands = [
        [sys.executable, 'parse_svg_v5.py', '--split', 'test', '--data_dir', str(inputs)],
        [sys.executable, 'tools/test.py', str(config_path), str(weight), '--out', str(work / 'results')],
    ]
    for index, cmd in enumerate(commands):
        with (work / f'step_{index + 1}.log').open('w', encoding='utf-8') as log:
            subprocess.run(cmd, cwd=root, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
        if index == 0:
            for path in files:
                parsed = json.loads((inputs / (path.stem + '_s2.json')).read_text())
                if not parsed['commands']:
                    raise RuntimeError('Empty preprocessed SVG: ' + path.name)
                svg_root = ET.parse(inputs / path.name).getroot()
                namespace = svg_root.tag[:-3]
                expected_count = sum(len(list(group.iter(namespace + tag)))
                                     for group in svg_root.iter(namespace + 'g')
                                     for tag in ('path', 'circle', 'ellipse'))
                if len(parsed['commands']) != expected_count:
                    raise RuntimeError('Preprocessor skipped SVG primitives; cannot align masks: ' + path.name)
    # Reject mismatched primitive counts before using these masks in CAD2Graph.
    import pickle
    manifest['padding_adapter'] = []
    for path in files:
        parsed = json.loads((inputs / (path.stem + '_s2.json')).read_text())
        prediction = work / 'results/pickle' / (path.stem + '.pkl')
        with prediction.open('rb') as stream:
            instances = pickle.load(stream)
        original_sha = digest(prediction)
        if remove_dataset_padding(instances, len(parsed['commands'])):
            backup = work / 'results/pickle_untrimmed' / prediction.name
            backup.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(prediction, backup)
            with prediction.open('wb') as stream:
                pickle.dump(instances, stream)
            manifest['padding_adapter'].append({
                'drawing': path.stem, 'raw_prediction_sha256': original_sha,
                'original_primitives': len(parsed['commands']), 'dataset_padded_length': 2048,
                'operation': 'remove only trailing synthetic dataset padding; preserve primitive order'})
    manifest['predictions_sha256'] = {p.name: digest(p) for p in sorted((work / 'results/pickle').glob('*.pkl'))}
    manifest['status'] = 'inference_complete; inspect smoke predictions before full benchmark'
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8')
    print(manifest_path)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
