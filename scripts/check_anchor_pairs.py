"""Post-hoc GT transitions; never consumed by the classifier or CSS."""
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.audit_css_anchors import MODEL, NEW, OLD, OUT, read, write
from scripts.evaluate_benchmark import bm, fold_label


def outcomes(path, polygons, targets, classes, folding):
    predictions = bm.load_system_spaces(str(path))
    mapping = bm.match_to_gt([shape for shape, types in predictions], polygons, 0.3)
    buckets = defaultdict(list)
    for (_, types), index in zip(predictions, mapping):
        if index >= 0:
            label = fold_label(types[0], folding) if types else bm.ABSTAIN
            buckets[index].append(label if label in classes or label == bm.ABSTAIN else bm.OUTSIDE)
    return {index: ('uncovered' if index not in buckets else
                    'correct' if bm.vote(buckets[index]) == label else 'incorrect')
            for index, label in enumerate(targets) if label in classes}


def compare(model):
    out = OUT / model
    base = NEW.parent.parent / model / 'CDT'
    records = read(out / 'manifest.json')['records']
    data = read(out / 'scores.json')
    classes, folding = data['label_space']['classes'], data['label_space']['folding']
    folders = {'current': base / 'e2e_CDT_FullEvidence', 'labels': out / 'e2e_CDT_LabelsOnly',
               'anchored': out / 'e2e_CDT_Anchored'}
    expected = {name: read(folder.parent / 'scores.json')['e2e_task']['CDT|' + folder.name.split('_')[-1]]
                for name, folder in folders.items()}
    pairs = [('current', 'labels'), ('labels', 'anchored'), ('current', 'anchored')]
    result = {}
    if model == MODEL:
        folders['old'] = OLD
        expected['old'] = read(OLD.parent / 'scores.json')['e2e_task']['CDT|LLMMultiStage']
        pairs.extend([('old', 'current'), ('old', 'anchored')])
        events = read(OUT / 'audit.json')['events']
        added = {(key, rid) for key, row in records.items() for rid in row['added_multi']}
        lost = {(row['key'], row['id']) for row in events}
        unresolved = [row for row in events if (row['key'], row['id']) not in added]
        result.update(restored=len(lost & added), outside_lost=len(added - lost),
                      restored_locked=sum(row['locked'] for row in events if (row['key'], row['id']) in added),
                      unresolved_no_lost_anchor=sum(not row['lost'] for row in unresolved),
                      unresolved_ids=[(row['key'], row['id']) for row in unresolved])
    stats = defaultdict(Counter)
    totals = defaultdict(Counter)
    changes = []
    for key in sorted(records):
        ids, polygons, raw = bm.load_gt(str(ROOT / 'output/v3/gt' / (key + '_gt.jsonld')))
        targets = [fold_label(label, folding) for label in raw]
        states = {name: outcomes(folder / (key + '.jsonld'), polygons, targets, classes, folding)
                  for name, folder in folders.items()}
        for name, rows in states.items():
            totals[name].update(rows.values())
        for index in states['current']:
            values = {name: rows[index] for name, rows in states.items()}
            for before, after in pairs:
                stats[before + '_to_' + after][values[before] + '_to_' + values[after]] += 1
            if len(set(values.values())) > 1:
                changes.append(dict(key=key, gt=ids[index], label=targets[index], **values))
    for name, counts in totals.items():
        reference = expected[name]['breakdown']
        assert sum(counts.values()) == reference['n_gt'] == 6383
        assert counts['correct'] == reference['n_correct'] and counts['uncovered'] == reference['n_uncovered']
    result.update(transitions=stats, adjacency_f1={name: row['topology']['aggregate']['f1'] for name, row in expected.items()})
    write(out / 'pairs.json', dict(result, changes=changes))
    print(model, result, flush=True)


if __name__ == '__main__':
    for model in (MODEL, 'Qwen3.7-Plus'):
        compare(model)
