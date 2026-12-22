"""Restore public model weights listed in models/public_weights.json.

Only verifies or downloads bytes; never imports torch or deserializes checkpoints.
Existing files with unexpected hashes are left untouched and reported as errors.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
import urllib.request
import zipfile


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def verify(path: Path, size: int, expected: str) -> None:
    if path.stat().st_size != size or sha256(path) != expected:
        raise ValueError(f'Size or SHA-256 mismatch: {path}')


def fetch(url: str, target: Path) -> None:
    request = urllib.request.Request(url, headers={'User-Agent': 'CAD2Graph-weight-restore/1.0'})
    with urllib.request.urlopen(request, timeout=120) as source, target.open('wb') as output:
        shutil.copyfileobj(source, output, length=1024 * 1024)


def restore(root: Path, row: dict, check_only: bool) -> None:
    target = root / row['path']
    if target.exists():
        verify(target, row['bytes'], row['sha256'])
        print(f"OK {row['path']}", flush=True)
        return
    if check_only:
        raise FileNotFoundError(f"MISSING {row['path']}")
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='cad2graph_weights_', dir=target.parent) as directory:
        temporary = Path(directory)
        downloaded = temporary / 'download'
        print(f"DOWNLOADING {row['name']}", flush=True)
        fetch(row.get('download_url', row['url']), downloaded)
        if 'archive_member' in row:
            verify(downloaded, row['archive_bytes'], row['archive_sha256'])
            candidate = temporary / 'checkpoint'
            with zipfile.ZipFile(downloaded) as archive:
                # Copy only the named checkpoint; do not overwrite the local YAML.
                with archive.open(row['archive_member']) as source, candidate.open('wb') as output:
                    shutil.copyfileobj(source, output, length=1024 * 1024)
        else:
            candidate = downloaded
        verify(candidate, row['bytes'], row['sha256'])
        # Exclusive creation preserves any file created concurrently by another process.
        with candidate.open('rb') as source, target.open('xb') as output:
            shutil.copyfileobj(source, output, length=1024 * 1024)
    print(f"RESTORED {row['path']}", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument('--check-only', action='store_true', help='Verify without network access or writes')
    parser.add_argument('--public-only', action='store_true',
                        help='Skip the separate project-trained VecFloorSeg checkpoint')
    args = parser.parse_args()
    root = args.root.resolve()
    manifest = json.loads((root / 'models/public_weights.json').read_text(encoding='utf-8'))
    errors = []
    for row in manifest['weights']:
        try:
            restore(root, row, args.check_only)
        except Exception as error:
            errors.append(f"{row['name']}: {error}")
    if not args.public_only:
        retained = manifest['retained_private_checkpoint']
        try:
            verify(root / retained['path'], retained['bytes'], retained['sha256'])
            print(f"OK retained {retained['path']}", flush=True)
        except Exception as error:
            errors.append(f'Retained project checkpoint: {error}; restore from the delivery, not from a generic model download.')
    for error in errors:
        print(f'ERROR {error}', flush=True)
    return 1 if errors else 0


if __name__ == '__main__':
    raise SystemExit(main())
