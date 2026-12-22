"""Finalize the two-stage VecFloorSeg adapter gate and export the winner."""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gate-dir', required=True, type=Path)
    parser.add_argument('--selected-dir', required=True, type=Path)
    args = parser.parse_args()

    gate = args.gate_dir.resolve()
    summary = json.loads((gate / 'summary.json').read_text(encoding='utf-8'))
    decision_path = gate / 'gate_decision.json'
    decision = json.loads(decision_path.read_text(encoding='utf-8'))
    best = decision['best_checkpoint_by_mode']
    current_label, candidate_label = best['current'], best['candidate']
    current_contour = summary['current'][current_label]
    candidate_contour = summary['candidate'][candidate_label]

    if candidate_contour['coverage'] < current_contour['coverage']:
        winner, reason = 'current', 'candidate coverage is lower'
        phase2 = None
    else:
        e2e = {}
        for mode, label in (('current', current_label), ('candidate', candidate_label)):
            scores_path = gate / mode / label / 'scores.json'
            scores = json.loads(scores_path.read_text(encoding='utf-8'))
            result = scores.get('e2e_task', {}).get('VecFloorSeg|LLMMultiStage')
            if not result or result.get('n_drawings') != 39:
                raise RuntimeError(f'{mode}: paired end-to-end result is incomplete')
            e2e[mode] = result['aggregate']
        tolerance = 1.0 / 1916.0
        delta = float(e2e['candidate']['accuracy']) - float(e2e['current']['accuracy'])
        if abs(delta) >= tolerance:
            winner = 'candidate' if delta > 0 else 'current'
            reason = 'higher end-to-end overall accuracy'
        else:
            tie_current = (e2e['current']['coverage'], e2e['current']['macro_f1'],
                           current_contour['one_to_one'], current_contour['miou_matched'])
            tie_candidate = (e2e['candidate']['coverage'], e2e['candidate']['macro_f1'],
                             candidate_contour['one_to_one'], candidate_contour['miou_matched'])
            winner = 'candidate' if tie_candidate >= tie_current else 'current'
            reason = 'accuracy tie resolved by coverage, macro-F1, one-to-one, mIoU'
        phase2 = {'tolerance': tolerance, 'metrics': e2e, 'accuracy_delta': delta}

    label = best[winner]
    source = Path(summary[winner][label]['checkpoint'])
    source_hash = sha256(source)
    selected = args.selected_dir.resolve()
    selected.mkdir(parents=True, exist_ok=True)
    target = selected / f'{winner}_{label}.ckpt'
    if target.exists() and sha256(target) != source_hash:
        raise RuntimeError(f'refusing to overwrite different checkpoint: {target}')
    if not target.exists():
        shutil.copy2(source, target)

    decision.update({
        'selected_adapter_mode': winner,
        'selected_checkpoint': label,
        'selected_checkpoint_source': str(source),
        'selected_checkpoint_copy': str(target),
        'selected_checkpoint_sha256': source_hash,
        'reason': reason,
        'phase2': phase2,
    })
    decision_path.write_text(json.dumps(decision, ensure_ascii=False, indent=2),
                             encoding='utf-8')
    print(json.dumps(decision, ensure_ascii=False, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
