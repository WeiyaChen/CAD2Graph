"""Create or verify a SHA-256 inventory of benchmark artefacts."""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.run_benchmark import RUNS, benchmark_keys, produced_keys


def digest(path: Path) -> str:
    error: OSError | None = None
    for attempt in range(5):
        try:
            sha = hashlib.sha256()
            with path.open('rb') as stream:
                for block in iter(lambda: stream.read(1024 * 1024), b''):
                    sha.update(block)
            return sha.hexdigest()
        except OSError as exc:
            error = exc
            time.sleep(0.1 * (attempt + 1))
    raise RuntimeError(f'cannot hash {path}: {error}') from error


def build_inventory(base: Path, inventory_path: Path) -> dict[str, str]:
    paths = sorted(p for p in base.rglob('*') if p.is_file() and p != inventory_path)
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        values = list(pool.map(digest, paths))
    return {
        str(path.relative_to(base)).replace('\\', '/'): value
        for path, value in zip(paths, values)
    }


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser()
    parser.add_argument('--bench-dir', type=Path, default=root / 'output' / 'bench')
    parser.add_argument('--verify', action='store_true')
    parser.add_argument('--require-complete', action='store_true',
                        help='Refuse an archive missing any traditional cell or ACD branch')
    args = parser.parse_args()
    base = args.bench_dir.resolve()
    inventory_path = base / 'sha256.json'
    if args.require_complete:
        keys = benchmark_keys(str(root / 'output' / 'gt'), ('sample',))
        required = [name for name, *_ in RUNS if 'VLM' not in name]
        required += ['ablation_acd_off_RGP_LLMMultiStage',
                     'ablation_acd_off_CDT_LLMMultiStage']
        gaps = {name: sorted(keys - produced_keys(str(base / name)))
                for name in required if produced_keys(str(base / name)) != keys}
        if gaps:
            raise SystemExit('incomplete benchmark: ' + ', '.join(
                f'{name}={len(missing)} missing' for name, missing in gaps.items()))
        with (base / 'manifest.json').open(encoding='utf-8') as stream:
            manifest = json.load(stream)
        bad_records = [name for name in required
                       if manifest.get('runs', {}).get(name, {}).get('n_bench_covered') != len(keys)
                       or manifest['runs'][name].get('returncode', 0) != 0]
        if bad_records:
            raise SystemExit(f'incomplete manifest runs: {bad_records}')
        from scripts.evaluate_benchmark import validate_sagee_provenance
        for name in ('type_SAGEE', 'e2e_CDT_SAGEE', 'e2e_RGP_SAGEE',
                     'e2e_VecFloorSeg_SAGEE'):
            validate_sagee_provenance(
                {'name': name, 'dir': str(base / name)}, str(root / 'output' / 'gt'),
                str(root / 'data' / 'cad2graph_sagee_gtc.labels.json'),
                ('sample',), str(root))
        for contour in ('RGP', 'CDT'):
            on = base / f'e2e_{contour}_LLMMultiStage'
            off = base / f'ablation_acd_off_{contour}_LLMMultiStage'
            on_pre = {p.name: digest(p) for p in on.glob('*_pre_acd.jsonld')}
            off_pre = {p.name: digest(p) for p in off.glob('*_pre_acd.jsonld')}
            if len(on_pre) != len(keys) or on_pre != off_pre:
                raise SystemExit(f'{contour}: pre-ACD branch hashes differ')
        for name in ('manifest.json', 'scores.json', 'per_class_f1.md'):
            if not (base / name).is_file():
                raise SystemExit(f'missing archive component: {name}')
        artifacts = list((base / 'vecfloorseg_inference').glob('*/inference_manifest.json'))
        if len(artifacts) != len(keys):
            raise SystemExit(f'VecFloorSeg intermediates: {len(artifacts)}/{len(keys)}')
        for path in artifacts:
            with path.open(encoding='utf-8') as stream:
                record = json.load(stream)
            for field in ('result_pkl', 'triangles_npz'):
                if not (path.parent / record[field]).is_file():
                    raise SystemExit(f'missing VecFloorSeg {field}: {path.parent}')
    if args.verify:
        with inventory_path.open(encoding='utf-8') as stream:
            inventory = json.load(stream)
        current = build_inventory(base, inventory_path)
        if current != inventory['files']:
            missing = set(inventory['files']) - set(current)
            extra = set(current) - set(inventory['files'])
            changed = {p for p in set(current) & set(inventory['files'])
                       if current[p] != inventory['files'][p]}
            raise SystemExit(f'archive mismatch: missing={sorted(missing)}, '
                             f'extra={sorted(extra)}, changed={sorted(changed)}')
        print(f'verified {len(current)} files')
        return 0
    files = build_inventory(base, inventory_path)
    with inventory_path.open('w', encoding='utf-8') as stream:
        json.dump({'algorithm': 'SHA-256', 'files': files}, stream,
                  ensure_ascii=False, indent=2)
    print(f'archived {len(files)} files to {inventory_path}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
