"""Re-evaluate the 62 previously scored conditions without editing their files.
Add strict per-drawing coverage and diagnostics wherever a graph has a node task.
"""
from measure import *
def replay(ix):
    rec=unpack(TASK/'scores'/f'{ix:02d}.json.gz')
    target=rec['scores']
    args=({'name':rec['method'],'dir':rec['folder']},'output/v3/gt',KEYS)
    old=bm.match_to_gt
    try:
        bm.match_to_gt=strict
        threshold=rec['threshold']
        if 'function' in target:assert ev.evaluate_type(*args,L,threshold)==target['function'],ix
        if 'graph' in target:assert ev.evaluate_topology(*args,threshold)==target['graph'],ix
        if not ('function' in target or 'contour' in target):return None
        c=ev.evaluate_contour(*args,threshold,raw=rec['raw'])
        if 'contour' in target:assert c==target['contour']
        if 'function' in target:assert c['aggregate']['n_covered_gt']==target['function']['n_covered_gt']
        return c['per_drawing']
    finally:bm.match_to_gt=old
def contents():
    with ProcessPoolExecutor(5) as pool:cases0=list(pool.map(replay,range(62)))
    rows=[]
    for i,v in enumerate([*existing(),*additional()]):
        z=v['scores']
        contours=cases0[i] if i<62 else z['contour']['per_drawing']
        for key in KEYS:
            parts={k:sc['per_drawing'][key] for k,sc in z.items()}
            f=parts.get('function',{});c=contours[key] if contours else {};g=parts.get('graph',{})
            rows.append(dict(task=v['task'],method=v['method'],drawing=key,iou=v['threshold'],n_gt=c.get('n_gt'),
                covered=c.get('n_covered_gt'),coverage=c.get('coverage'),matched=c.get('n_matched'),
                miou=c.get('miou_matched') if c.get('n_matched') else None,
                correct=round(f['n_gt']*f['accuracy']) if f else None,accuracy=f.get('accuracy'),macro_f1=f.get('macro_f1'),
                **{k:g.get(k) for k in ('tp','fp','fn','precision','recall','f1','unmatched_edges')}))
    assert len(rows)==13580
    table(DEST/'by_drawing.csv',rows)
    print('All 62 archived conditions reproduced. Detailed scores for',len(rows),'rows.')
if __name__=='__main__':contents()
