"""Audit frozen Flash CDT predictions independently of the repair."""
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.run_committee_agent import read, write, spaces, labels, geometry
from shapely.wkt import loads
from src.experiment import bench_metrics
from src.spatial.classifiers.normalizers import DictionaryTextLabelNormalizer

BENCH = ROOT / 'output/v3/bench'
MODEL = 'DeepSeek-V4-Flash-0731'
OLD = BENCH / MODEL / 'e2e_CDT_LLMMultiStage'
NEW = BENCH / 'full_evidence_20261214' / MODEL / 'CDT'
OUT = BENCH / 'anchor_recovery_20261214'


def example(graph):
    gt_ids, polygons, types = bench_metrics.load_gt(str(ROOT / 'output/v3/gt/2suite (2)_gt.jsonld'))
    result = []
    for rid, node in spaces(graph).items():
        if not rid.startswith('inst:Space_001'):
            continue
        shape = loads(bench_metrics._wkt_of(node))
        overlap, index = max((shape.intersection(poly).area / shape.union(poly).area, index)
                             for index, poly in enumerate(polygons))
        result.append(dict(id=rid, labels=labels(node), area=shape.area / 1e6,
                           anchors=node.get('props:textAnchors', []), best_gt=gt_ids[index],
                           gt_label=types[index], iou=overlap))
    return result


def audit():
    totals, texts, missing, events = Counter(), Counter(), Counter(), []
    dictionary = DictionaryTextLabelNormalizer()
    case = {}
    for path in sorted(OLD.glob('*_pre_acd.jsonld')):
        key = path.name.removesuffix('_pre_acd.jsonld')
        trace = NEW / 'traces' / key
        old, new = read(path), read(trace / 'pre_css.jsonld')
        assert geometry(old) == geometry(new), key
        old_final, new_final = read(OLD / (key+'.jsonld')), read(NEW / 'e2e_CDT_FullEvidence' / (key+'.jsonld'))
        before, after = spaces(old), spaces(new)
        old_post, new_post = spaces(old_final), spaces(new_final)
        routing = read(trace / 'pipeline_audit.json')
        reviews = {row['room_id']: row for row in read(trace / 'context_stage/normalization_audit.json')['reviews']}
        totals.update(drawings=1, initial=len(before), old_final=len(old_post), new_final=len(new_post))
        for rid, node in before.items():
            old_multi, new_multi = len(labels(node)) >= 2, len(labels(after[rid])) >= 2
            totals.update(old_multi=int(old_multi), new_multi=int(new_multi), gained_multi=int(new_multi and not old_multi),
                          old_split=int(rid not in old_post), new_split=int(rid not in new_post))
            if not old_multi or new_multi:
                continue
            lost = [anchor for anchor in node.get('props:textAnchors', []) if anchor not in after[rid].get('props:textAnchors', [])]
            lost_texts = [anchor['raw_text'] for anchor in lost]
            texts.update(lost_texts)
            missing.update(text for text in lost_texts if not dictionary.normalize([text]))
            locked = rid in routing['locked_ids']
            totals.update(lost_multi=1, lost_previously_split=int(rid not in old_post), locked=int(locked),
                          reviewed=int(rid in reviews), locked_reviewed=int(locked and rid in reviews),
                          arbitrated=int(rid in routing['disagreement_ids']), no_lost_anchor=int(not lost))
            events.append(dict(key=key, id=rid, old=labels(node), new=labels(after[rid]), lost=lost,
                               locked=locked, review=reviews.get(rid), old_split=rid not in old_post))
        if key == '2suite (2)':
            case = {name: example(graph) for name, graph in [('old',old), ('new',new), ('old_final',old_final), ('new_final',new_final)]}
            request = read(trace / 'context_stage/01_query_request.json')
            case['sent'] = json.loads(request['messages'][1]['content'].split('全图摘要：', 1)[1])['inst:Space_001']
            case['review'] = reviews.get('inst:Space_001')
    assert totals['drawings'] == 140
    scores = {}
    for version, folder, method in [('old',OLD.parent,'LLMMultiStage'), ('new',NEW,'FullEvidence')]:
        data = read(folder / 'scores.json')
        for mode, field in [('off','acd_ablation'), ('on','e2e_task')]:
            scores[version+'_'+mode] = data[field]['CDT|'+method]['breakdown']
    result = dict(totals=totals, lost_texts=texts, dictionary_misses=missing, case=case, scores=scores)
    write(OUT / 'audit.json', dict(result, events=events))
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    audit()
