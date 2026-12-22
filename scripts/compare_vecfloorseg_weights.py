"""A/B test VecFloorSeg adapter modes and checkpoints on the 39 CAD plans."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_STAGES = (50, 100, 150)
MODES = ('current', 'candidate')


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def run(command: list[str], *, env: dict[str, str] | None = None) -> None:
    print('+', ' '.join(command), flush=True)
    subprocess.run(command, cwd=ROOT, env=env, check=True)


def rank(metrics: dict) -> tuple[float, float, float]:
    return (float(metrics['coverage']), float(metrics['one_to_one']),
            float(metrics['miou_matched']))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--legacy', type=Path, default=ROOT / 'models/selected/VecFloorSeg/best1.ckpt')
    parser.add_argument('--weights-dir', type=Path, required=True)
    parser.add_argument('--stages', type=int, nargs='+', default=list(DEFAULT_STAGES))
    parser.add_argument('--modes', choices=MODES, nargs='+', default=list(MODES))
    parser.add_argument('--output-dir', type=Path,
                        default=ROOT / 'output' / 'vecfloorseg_adapter_gate')
    parser.add_argument('--gt-dir', type=Path, default=ROOT / 'output' / 'gt')
    parser.add_argument('--force', action='store_true')
    args = parser.parse_args()

    if not os.environ.get('VECFLOORSEG_PYTHON'):
        parser.error('VECFLOORSEG_PYTHON must point to the inference environment')

    candidates = {'legacy': args.legacy.resolve()}
    candidates.update({f'epoch{epoch:03d}':
                       (args.weights_dir / f'epoch{epoch:03d}.ckpt').resolve()
                       for epoch in args.stages})
    for label, path in candidates.items():
        if not path.is_file() or path.stat().st_size == 0:
            parser.error(f'{label} checkpoint missing or empty: {path}')
    hashes = {label: sha256(path) for label, path in candidates.items()}
    legacy_before = hashes['legacy']

    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    summary: dict[str, dict[str, dict]] = {}
    per_drawing: list[dict] = []
    for mode in args.modes:
        summary[mode] = {}
        for label, checkpoint in candidates.items():
            bench_dir = output / mode / label
            bench_dir.mkdir(parents=True, exist_ok=True)
            provenance = bench_dir / 'checkpoint.json'
            expected = {'path': str(checkpoint), 'sha256': hashes[label],
                        'label': label, 'adapter_mode': mode}
            if provenance.exists():
                previous = json.loads(provenance.read_text(encoding='utf-8'))
                if any(previous.get(k) != v for k, v in expected.items()):
                    raise RuntimeError(f'{bench_dir} has incompatible provenance')
            else:
                provenance.write_text(json.dumps(expected, indent=2), encoding='utf-8')

            env = os.environ.copy()
            env['VECFLOORSEG_CKPT'] = str(checkpoint)
            env['VECFLOORSEG_ADAPTER_MODE'] = mode
            cmd = [sys.executable, str(ROOT / 'scripts' / 'run_benchmark.py'),
                   '--run', 'contour_VecFloorSeg', '--bench-dir', str(bench_dir),
                   '--gt-dir', str(args.gt_dir.resolve()), '--workers', '1']
            if args.force:
                cmd.append('--force')
            run(cmd, env=env)
            scores_path = bench_dir / 'scores.json'
            run([sys.executable, str(ROOT / 'scripts' / 'evaluate_benchmark.py'),
                 '--bench-dir', str(bench_dir), '--gt-dir', str(args.gt_dir.resolve()),
                 '--out-json', str(scores_path)])
            scores = json.loads(scores_path.read_text(encoding='utf-8'))
            result = scores['contour_task']['VecFloorSeg']
            if result['n_drawings'] != 39:
                raise RuntimeError(f'{mode}/{label}: expected 39 drawings, '
                                   f'got {result["n_drawings"]}')
            aggregate = {'checkpoint': str(checkpoint), 'sha256': hashes[label],
                         'n_drawings': result['n_drawings'], **result['aggregate']}
            summary[mode][label] = aggregate
            for drawing, metrics in sorted(result['per_drawing'].items()):
                per_drawing.append({'adapter_mode': mode, 'checkpoint': label,
                                    'drawing': drawing, **metrics})

    if sha256(args.legacy.resolve()) != legacy_before:
        raise RuntimeError('legacy checkpoint changed during comparison')

    best = {mode: max(values, key=lambda label: rank(values[label]))
            for mode, values in summary.items()}
    current_best = best.get('current')
    candidate_best = best.get('candidate')
    phase1_passed = bool(current_best and candidate_best and
        summary['candidate'][candidate_best]['coverage'] >=
        summary['current'][current_best]['coverage'])
    decision = {
        'selection_rule': ['coverage', 'one_to_one', 'miou_matched'],
        'best_checkpoint_by_mode': best,
        'phase1_passed': phase1_passed,
        'phase2_required': phase1_passed,
        'selected_adapter_mode': None if phase1_passed else 'current',
        'note': ('Run the paired end-to-end gate when phase1_passed is true; '
                 'otherwise retain current.'),
    }
    (output / 'summary.json').write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    (output / 'gate_decision.json').write_text(
        json.dumps(decision, ensure_ascii=False, indent=2), encoding='utf-8')
    fields = sorted({key for row in per_drawing for key in row})
    with (output / 'per_drawing.csv').open('w', newline='', encoding='utf-8-sig') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(per_drawing)
    print(json.dumps(decision, ensure_ascii=False, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
