"""Export the tested results separately from the publication tables."""
from verify_plus import *
import zipfile
def pct(v):return f'{v*100:.2f}%'
def row(xs):return '| '+' | '.join(map(str,xs))+' |'
def build():
    entries=[];drawings=[];overall=[]
    for i in range(4,9):
        s=read(path(i)/'scores.json')
        z=read(path(i)/'verified_post.json')
        contours=read(path(i)/'verified_pre.json')['contour']
        tp=z['adjacency']['aggregate']
        pre,post=s['pre'],s['post']
        overall.append(dict(round=i,pre_count=pre['n_sys'],pre_covered=pre['n_covered_gt'],pre_coverage=pre['coverage'],
            pre_miou=pre['miou_matched'],pre_one_to_one=pre['one_to_one'],pre_strict50=pre['strict50'],
            post_count=post['n_sys'],post_covered=post['n_covered_gt'],post_coverage=post['coverage'],
            post_miou=post['miou_matched'],post_one_to_one=post['one_to_one'],post_strict50=post['strict50'],
            **{k:s[k] for k in ('correct','accuracy','conditional','macro_f1','stop')},adjacency_f1=tp['f1'],**tp))
        for idx,label in enumerate(L.classes):
            counts=s['cm'][idx]
            entries.append(dict(round=i,label=label,support=sum(counts),correct=counts[idx],recall=counts[idx]/sum(counts),f1=z['function']['aggregate']['f1_by_class'][idx]))
        for k,v in sorted(z['function']['per_drawing'].items()):
            b=z['contour']['per_drawing'][k]
            gt=v['n_gt']
            drawings.append(dict(round=i,key=k,n_gt=gt,pre_covered=contours['per_drawing'][k]['n_covered_gt'],
                post_covered=b['n_covered_gt'],correct=round(gt*v['accuracy']),post_regions=b['n_sys'],
                post_miou=b['miou_matched'],accuracy=v['accuracy'],**z['adjacency']['per_drawing'][k]))
        assert sum(x['correct'] for x in drawings if x['round']==i)==s['correct']
    for dest,rows in [('per_class.csv',entries),('summary.csv',overall),('per_drawing.csv',drawings)]:
        if (ROOT/dest).exists():
            assert list(csv.DictReader((ROOT/dest).open(encoding='utf-8-sig')))==[{k:str(v) for k,v in row.items()} for row in rows]
        else:table(ROOT/dest,rows)
    assert [e['stop'] for e in overall]==[False]*4+[True]
    assert len(drawings)==700 and len(entries)==70
    for i in range(4,9):
        for metric in ('tp','fp','fn'):
            assert sum(x[metric] for x in drawings if x['round']==i)==overall[i-4][metric]
    target=[r for r in overall if r['post_coverage']>=.85 and r['accuracy']>=.75 and r['macro_f1']>=.75 and r['adjacency_f1']>=.60]
    assert [e['round'] for e in target]==[7,8]
    assert max(target,key=lambda x:x['accuracy'])['round']==8
    print('verified',len(overall),'rounds,',len(drawings),'drawings.')
if __name__=='__main__':build()
