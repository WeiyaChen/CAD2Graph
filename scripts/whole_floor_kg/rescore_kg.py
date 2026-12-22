"""Recompute scores from both sets of files using the unchanged strict evaluator."""
import argparse
import gzip
import json
from build import OUT, POST, CACHE, SCORES, SOURCES, read, sha, save, Path
from measure import bm, ev, strict, L, KEYS, GT, metrics, unpack


def score(folder):
    args = ({'name':'CAD2KG','dir':str(folder)},'output/v3/gt',KEYS)
    old = bm.match_to_gt
    try:
        bm.match_to_gt = strict
        return {'function':ev.evaluate_type(*args,L,.5),
                'graph':ev.evaluate_topology(*args,.5),
                'contour':ev.evaluate_contour(*args,.5,raw=False)}
    finally:
        bm.match_to_gt = old


def snapshot(folder):
    assert sorted(p.stem for p in folder.glob('*.jsonld')) == sorted(SOURCES)
    return {n:sha(folder/(n+'.jsonld')) for n in sorted(SOURCES)}


def main(out):
    gt = read(CACHE/'manifest.json')['gt']
    assert len(KEYS)==140 and gt=={n:sha(GT[n]) for n in KEYS}
    assert snapshot(POST)==SOURCES
    after = snapshot(out/'graphs')
    record = unpack(SCORES)
    print('Rescoring frozen predictions',flush=True)
    a = score(POST)
    assert a==record['scores']
    print('Rescoring whole-floor knowledge graphs',flush=True)
    b = score(out/'graphs')
    assert snapshot(POST)==SOURCES and snapshot(out/'graphs')==after
    assert gt=={n:sha(GT[n]) for n in KEYS}
    assert a==b
    recheck = {}
    for task in a:
        assert sorted(a[task]['per_drawing'])==KEYS
        recheck[task] = sum(a[task]['per_drawing'][k]==b[task]['per_drawing'][k] for k in KEYS)
    result = dict(drawings=len(KEYS),threshold=.5,comparison='>',method='CAD2KG',
                  identical_drawings=recheck,before=metrics(a),after=metrics(b),
                  matching_archive=True,unchanged_full_results=True)
    print(result,flush=True)
    for name,scores,hashes in [('before',a,SOURCES),('after',b,after)]:
        with gzip.open(out/(name+'.json.gz'),'xt',encoding='utf8') as f:
            json.dump(dict(scores=scores,sha256=hashes,gt=gt),f,ensure_ascii=False,allow_nan=False)
    save(out/'metrics.json',result)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=OUT)
    main(parser.parse_args().output)
