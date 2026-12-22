"""Run the 200-epoch VecFloorSeg recipe and export four stage checkpoints.

Run this on the GPU server from the dedicated vecfloorseg conda environment,
inside tmux. The output directory must be new unless --resume is given.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VF_ROOT = ROOT / 'third_party' / 'VecFloorSeg'
STAGES = (50, 100, 150, 200)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def run_training(*, dataset: Path, output: Path, workers: int,
                 batch_size: int, learning_rate: float, max_epoch: int,
                 resume_epoch: int | None = None) -> None:
    cmd = [sys.executable, 'graphgym/main.py', '--cfg',
           'graphgym/configs/CUBI.yaml', 'seed', '0',
           'dataset.dir', str(dataset), 'out_dir', str(output),
           'num_workers', str(workers), 'optim.max_epoch', str(max_epoch),
           'train.batch_size', str(batch_size),
           'optim.base_lr', str(learning_rate)]
    if resume_epoch is not None:
        cmd += ['train.auto_resume', 'True', 'train.epoch_resume',
                str(resume_epoch)]
    print('+', ' '.join(cmd), flush=True)
    subprocess.run(cmd, cwd=VF_ROOT, check=True)


def export_checkpoints(run_dir: Path, output: Path) -> None:
    export_dir = output / 'snapshots'
    export_dir.mkdir(parents=True, exist_ok=True)
    manifest = {'training_run': str(run_dir), 'checkpoints': {}}
    for epoch in STAGES:
        source = run_dir / 'ckpt' / f'{epoch - 1}.ckpt'
        if not source.is_file() or source.stat().st_size == 0:
            raise RuntimeError(f'missing stage checkpoint: {source}')
        target = export_dir / f'epoch{epoch:03d}.ckpt'
        source_hash = sha256(source)
        if target.exists():
            if sha256(target) != source_hash:
                raise RuntimeError(f'export exists with different content: {target}')
        else:
            shutil.copy2(source, target)
        if sha256(target) != source_hash:
            raise RuntimeError(f'checkpoint copy failed verification: {target}')
        manifest['checkpoints'][f'epoch{epoch:03d}'] = {
            'source': str(source), 'path': str(target), 'sha256': source_hash,
            'bytes': target.stat().st_size,
        }

    val_dir = run_dir / 'val'
    rows: dict[int, dict] = {}
    for path in sorted(val_dir.glob('stats_*.json')):
        for line in path.read_text(encoding='utf-8').splitlines():
            if line.strip():
                row = json.loads(line)
                rows[int(row['epoch'])] = {'epoch': int(row['epoch']),
                                           'mIoU': row.get('mIoU'),
                                           'IoU': row.get('IoU')}
    if rows:
        (output / 'validation_curve.json').write_text(
            json.dumps([rows[index] for index in sorted(rows)], indent=2),
            encoding='utf-8')
    manifest['validation_points'] = len(rows)
    (output / 'snapshots.json').write_text(json.dumps(manifest, indent=2),
                                           encoding='utf-8')
    print('Exported four verified checkpoints to', export_dir, flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', required=True, type=Path)
    parser.add_argument('--output-dir', required=True, type=Path)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--learning-rate', type=float, default=0.01)
    parser.add_argument('--resume', action='store_true',
                        help='Continue from the latest numbered stage checkpoint')
    args = parser.parse_args()
    dataset, output = args.dataset.resolve(), args.output_dir.resolve()
    for name in ('train', 'val', 'test'):
        for required in (f'{name}.txt', f'merge_{name}_phase_V10.pkl'):
            if not (dataset / required).is_file():
                parser.error(f'dataset file missing: {dataset / required}')
    if not (dataset / 'img_dir').is_dir():
        parser.error(f'dataset image directory missing: {dataset / "img_dir"}')
    if not (VF_ROOT / 'graphgym' / 'main.py').is_file():
        parser.error(f'VecFloorSeg source missing: {VF_ROOT}')
    if args.workers < 0:
        parser.error('--workers must be nonnegative')
    if args.batch_size < 1 or args.learning_rate <= 0:
        parser.error('batch size and learning rate must be positive')

    import torch
    if not torch.cuda.is_available():
        parser.error('CUDA is unavailable in this Python environment')
    gpu_name = torch.cuda.get_device_name(0)
    if '3080 Ti' not in gpu_name:
        parser.error(f'expected RTX 3080 Ti, found {gpu_name}')
    print('GPU:', gpu_name,
          'VRAM:', torch.cuda.get_device_properties(0).total_memory, flush=True)

    run_dir = output / 'CUBI' / '0'
    ckpt_dir = run_dir / 'ckpt'
    recipe_path = output / 'recipe.json'
    recipe = {'dataset': str(dataset), 'gpu': gpu_name,
              'workers': args.workers, 'batch_size': args.batch_size,
              'learning_rate': args.learning_rate, 'max_epoch': 200,
              'seed_override': 0}
    numbered = sorted((int(path.stem), path) for path in ckpt_dir.glob('*.ckpt')
                      if path.stem.isdigit())
    if args.resume:
        if not recipe_path.is_file() or json.loads(recipe_path.read_text(encoding='utf-8')) != recipe:
            parser.error('resume recipe differs from the original run')
        if not numbered:
            parser.error('--resume requested, but no numbered checkpoint exists')
        resume_epoch = numbered[-1][0]
        if resume_epoch >= 199:
            print('200-epoch checkpoint already exists; exporting only', flush=True)
        else:
            run_training(dataset=dataset, output=output, workers=args.workers,
                         batch_size=args.batch_size,
                         learning_rate=args.learning_rate,
                         max_epoch=200, resume_epoch=resume_epoch)
    else:
        if output.exists():
            parser.error(f'output already exists; choose a new directory or --resume: {output}')
        smoke = output.parent / (output.name + '_smoke')
        if smoke.exists():
            parser.error(f'smoke output already exists: {smoke}')
        run_training(dataset=dataset, output=smoke, workers=args.workers,
                     batch_size=args.batch_size,
                     learning_rate=args.learning_rate, max_epoch=1)
        output.mkdir(parents=True, exist_ok=False)
        recipe_path.write_text(json.dumps(recipe, indent=2), encoding='utf-8')
        run_training(dataset=dataset, output=output, workers=args.workers,
                     batch_size=args.batch_size,
                     learning_rate=args.learning_rate, max_epoch=200)

    export_checkpoints(run_dir, output)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
