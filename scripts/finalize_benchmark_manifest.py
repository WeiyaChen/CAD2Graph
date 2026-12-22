"""Merge an externally run VecFloorSeg contour batch into the local manifest.

The GPU-server inference artifacts are copied back verbatim, so the local
benchmark runner sees 39/39 and correctly skips this run. This command records
that completed run without recomputing any contours or changing predictions.
"""
from __future__ import annotations

import collections
import datetime
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.run_benchmark import benchmark_keys, produced_keys  # noqa: E402

BENCH = ROOT / 'output' / 'bench'


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def main() -> int:
    expected = benchmark_keys(str(ROOT / 'output' / 'gt'), ('sample',))
    contour = BENCH / 'contour_VecFloorSeg'
    if produced_keys(str(contour)) != expected:
        raise RuntimeError('VecFloorSeg contour batch is not 39/39')
    raw = {p.name.removesuffix('_raw.jsonld') for p in contour.glob('*_raw.jsonld')}
    artifacts = list((BENCH / 'vecfloorseg_inference').glob('*/inference_manifest.json'))
    if len(raw) != len(expected) or len(artifacts) != len(expected):
        raise RuntimeError('VecFloorSeg raw graphs or intermediates are incomplete')

    names: set[str] = set()
    devices: collections.Counter[str] = collections.Counter()
    hashes: set[str] = set()
    for path in artifacts:
        with path.open(encoding='utf-8') as stream:
            record = json.load(stream)
        name = record['drawing']
        if name in names or name not in raw:
            raise RuntimeError(f'duplicate or unexpected VecFloorSeg artifact: {name}')
        names.add(name)
        for field in ('result_pkl', 'triangles_npz'):
            if not (path.parent / record[field]).is_file():
                raise RuntimeError(f'missing {field} for {name}')
        hashes.add(record['checkpoint_sha256'])
        log = (path.parent / 'inference.log').read_text(encoding='utf-8')
        device = record.get('device')
        if device is None:
            device = 'cuda:0' if ' device cuda:0 ' in log else None
        if device not in ('cpu', 'cuda:0') or f' device {device} ' not in log:
            raise RuntimeError(f'unknown VecFloorSeg device for {name}')
        devices[device] += 1
    if names != raw or len(hashes) != 1 or hashes != {sha256(ROOT / 'models/selected/VecFloorSeg/best1.ckpt')}:
        raise RuntimeError('VecFloorSeg drawing or checkpoint provenance mismatch')

    manifest_path = BENCH / 'manifest.json'
    with manifest_path.open(encoding='utf-8') as stream:
        manifest = json.load(stream)
    manifest['runs']['contour_VecFloorSeg'] = {
        'contour_algo': 'VecFloorSeg',
        'classifier_algo': 'NoOp',
        'output_dir': 'output/bench/contour_VecFloorSeg',
        'returncode': 0,
        'n_produced': len(expected),
        'n_bench_covered': len(expected),
        'n_bench': len(expected),
        'missing': [],
        'checkpoint_sha256': next(iter(hashes)),
        'inference_devices': dict(sorted(devices.items())),
        'note': 'External server inference; 39 one-time predictions, reused downstream',
    }
    manifest['generated_at'] = datetime.datetime.now().isoformat(timespec='seconds')
    with manifest_path.open('w', encoding='utf-8') as stream:
        json.dump(manifest, stream, ensure_ascii=False, indent=2)
    print(f'VecFloorSeg manifest: {len(expected)}/{len(expected)}, devices={dict(devices)}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
