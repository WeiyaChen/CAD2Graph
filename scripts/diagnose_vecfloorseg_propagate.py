"""Temporarily instrument an isolated VecFloorSeg copy for a PyG signature check."""
from __future__ import annotations

import argparse
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument('--vf-root', type=Path, required=True)
    parser.add_argument('--restore', action='store_true')
    args = parser.parse_args()
    path = args.vf_root / 'graphgym/custom_graphgym/layer/adaptive_ori_dual_layer.py'
    backup = path.with_suffix(path.suffix + '.diag_orig')
    if args.restore:
        if not backup.is_file():
            raise FileNotFoundError(backup)
        path.write_bytes(backup.read_bytes())
        print('restored diagnostic patch')
        return 0
    if backup.exists():
        raise RuntimeError('diagnostic patch already applied')
    text = path.read_text(encoding='utf-8')
    head, marker, tail = text.partition("@register_layer('NodeLayer1')")
    if not marker:
        raise RuntimeError('NodeLayer1 not found')
    needle = """    def forward(self, batch):
        fplanGraph, venoGraph = batch
        x1 = self.conv1(
"""
    replacement = """    def forward(self, batch):
        import inspect
        print('CAD2GRAPH_PROPAGATE_DIAG', type(self.conv1),
              inspect.signature(self.conv1.propagate),
              self.conv1.propagate.__module__,
              self.conv1.propagate.__code__.co_varnames, flush=True)
        fplanGraph, venoGraph = batch
        x1 = self.conv1(
"""
    if tail.count(needle) != 1:
        raise RuntimeError('NodeLayer1 forward block not found exactly once')
    backup.write_bytes(path.read_bytes())
    path.write_text(head + marker + tail.replace(needle, replacement), encoding='utf-8')
    print('diagnostic patch applied')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
