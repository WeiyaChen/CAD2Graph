"""Strict, portable routing for out-of-fold SAGE-E benchmark inference."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def load_holdout(folds_dir: Path, expected_keys: set[str], labels_path: Path) -> dict[str, dict]:
    """Reject incomplete/overlapping folds and incompatible weight sidecars.

    The historical manifest contains absolute paths from another machine. Only the
    fold number is trusted; weights and sidecars must live in ``folds_dir``.
    """
    folds_dir = Path(folds_dir).resolve()
    with (folds_dir / 'folds.json').open(encoding='utf-8') as stream:
        manifest = json.load(stream)
    with Path(labels_path).open(encoding='utf-8') as stream:
        target_labels = json.load(stream)
    route: dict[str, dict] = {}
    reference_meta = None
    seen_folds: set[int] = set()
    for entry in manifest['folds']:
        fold = int(entry['fold'])
        if fold in seen_folds:
            raise ValueError(f'duplicate fold number: {fold}')
        seen_folds.add(fold)
        stem = folds_dir / f'fold_{fold}'
        weights = stem.with_suffix('.npz')
        labels = Path(str(stem) + '.labels.json')
        meta = Path(str(stem) + '.meta.json')
        for path in (weights, labels, meta):
            if not path.is_file():
                raise FileNotFoundError(path)
        with labels.open(encoding='utf-8') as stream:
            if json.load(stream) != target_labels:
                raise ValueError(f'fold {fold}: labels differ from benchmark labels')
        with meta.open(encoding='utf-8') as stream:
            fold_meta = json.load(stream)
        if reference_meta is None:
            reference_meta = fold_meta
        elif fold_meta != reference_meta:
            raise ValueError(f'fold {fold}: model metadata differs')
        if fold_meta.get('n_class') != len(target_labels['classes']):
            raise ValueError(f'fold {fold}: class count differs')
        norm = Path(str(stem) + '.norm.json')
        if bool(fold_meta.get('normalize')) != norm.is_file():
            raise ValueError(f'fold {fold}: normalization sidecar mismatch')
        for key in entry['test_keys']:
            if key in route:
                raise ValueError(f'duplicate test key: {key}')
            route[key] = {
                'fold': fold, 'weights': str(weights), 'weights_sha256': sha256(weights),
                'labels': str(labels), 'norm': str(norm) if norm.is_file() else None,
            }
    if set(route) != set(expected_keys):
        raise ValueError(f'fold coverage mismatch: missing={sorted(expected_keys - set(route))}, '
                         f'extra={sorted(set(route) - expected_keys)}')
    if manifest.get('n_graph_total') != len(expected_keys):
        raise ValueError('fold manifest graph count mismatch')
    return route
