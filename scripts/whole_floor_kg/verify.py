"""Read files back, compare every frozen field and validate the new graph structure."""
import argparse
import csv
import gzip
from collections import Counter
from build import (OUT, POST, SOURCES, SCORES, Path, Point, restricted, read, sha,
                   ids, save, sh, source, normalized, group, json)


def inspect(n, out, keys):
    base, raw, trace = source(n)
    g = read(out/'graphs'/(n+'.jsonld'))
    assert all(g['@context'][k]==v for k,v in base['@context'].items())
    audit = read(out/'evidence'/(n+'.json'))
    assert audit['sources']==trace['sources']
    d = restricted(n)
    anchors = {(s,k,p.x,p.y) for row in d['notes'] for s in [row[2]]
               for k,p in normalized({'notes':[row]})}
    seen = set()
    nodes = {x['@id']:x for x in g['@graph']}
    assert len(nodes)==len(g['@graph'])
    def by_type(t):
        return {k:x for k,x in nodes.items() if t in x['@type']}
    rooms, elements, suites = by_type('bot:Space'), by_type('bot:Element'), by_type('bldg:Suite')
    assert len(rooms)+len(elements)+len(suites)==len(nodes)
    assert len(rooms)==len(base['@graph'])
    assert [{k:x[k] for k in ('@id','@type','geo:asWKT','bot:adjacentZone')}
            for x in rooms.values()]==base['@graph'], n
    assert {x['@id'] for x in raw}=={k for k,v in elements.items() if v['props:source']=='componentDetector'}
    for row in raw:
        found = elements[row['@id']]
        for k,v in row.items():
            if k=='geo:asWKT' and found.get('props:geometryBasis')=='linearSymbol':
                raw_shape = sh.from_wkt(v['@value'])
                line = sh.from_wkt(found[k]['@value'])
                assert raw_shape.area==0 and sh.make_valid(raw_shape).equals_exact(line,1e-8)
            else:
                assert (set(v)<=set(found[k]) if k=='@type' else found[k]==v)
    c = Counter()
    contained = set()
    edges = set()
    owner = set()
    attached = set()
    for uid,x in nodes.items():
        for rel,targets in [('bot:containsElement',elements),('bot:interfaceOf',rooms),
                            ('bot:adjacentZone',rooms),('bot:hasSpace',rooms)]:
            refs = ids(x,rel)
            assert len(refs)==len(set(refs)) and uid not in refs and set(refs)<=targets.keys()
        if uid in suites:
            members = set(ids(x,'bot:hasSpace'))
            assert members and not owner.intersection(members)
            owner.update(members)
            c['singleton_suites']+=len(members)==1
            continue
        w = x['geo:asWKT']
        p = sh.from_wkt(w if isinstance(w,str) else w['@value'])
        if x.get('props:geometryBasis')=='linearSymbol':
            assert uid in elements and p.is_valid and p.geom_type=='LineString' and p.length>0
            c['linear_symbols']+=1
        else:
            assert p.is_valid and p.area>0, (n,uid)
        if uid in rooms:
            assert x['props:hasArea']>0 and abs(x['props:hasArea']-p.area/1e6)<=.0050001
            corr = 'bldg:Corridor' in x['@type']
            assert x['props:clearWidth' if corr else 'props:hasShortSide']>0
            c['corridors']+=corr
            c['short_sides']+=not corr
            c['anchored_spaces']+=bool(x['props:textAnchors'])
            c['space_labels']+='props:roomLabel' in x
            for t in x['props:textAnchors']:
                key = (t['raw_text'],t['std_label'].split(':')[1],*t['coordinates'])
                assert key in anchors and key not in seen and p.contains(Point(t['coordinates']))
                seen.add(key)
                c['different_label']+='bldg:'+group(key[1]) not in x['@type']
            if 'props:roomLabel' in x:
                assert any(x['props:roomLabel']==t['raw_text'] and x['props:labelCoordinates']==t['coordinates']
                       and 'bldg:'+group(t['std_label'][5:]) in x['@type'] for t in x['props:textAnchors'])
            for j in ids(x,'bot:adjacentZone'):
                assert uid in ids(rooms[j],'bot:adjacentZone')
                edges.add(tuple(sorted([uid,j])))
            contained.update((uid,j) for j in ids(x,'bot:containsElement'))
        elif 'beo:Door' in x['@type']:
            assert x['props:clearWidth']>0
            if x['props:source']=='cadSwing':
                idx, = x['props:swingParts']
                assert d['parts'][idx][0]==x['props:sourceLayerGroup']
                c['wall_layer_doors']+=d['parts'][idx][0]=='wall'
            c['doors']+=1
            ends = ids(x,'bot:interfaceOf')
            status = x['props:connectionStatus']
            c[status]+=1
            assert status in ('paired','singleSide','unresolved','conflict')
            if status=='paired':
                assert len(ends)==2 and ends[1] in ids(rooms[ends[0]],'bot:adjacentZone')
                assert all(uid in ids(rooms[j],'bot:containsElement') for j in ends)
                assert any(kind==x['props:connectionBasis'] and
                           [f'inst:pred_{i}' for i in pair]==sorted(ends,key=lambda s:int(s.split('_')[-1]))
                           for kind,score,pair in audit['doors'][uid])
                attached.add(tuple(sorted(ends)))
            else:
                assert not ends and 'props:connectionBasis' not in x
        elif 'beo:Window' in x['@type']:
            c['windows']+=1
        else:
            c['other_components']+=1
    assert len(seen)+len(audit['outsideText'])==len(anchors)
    assert len(audit['differentLabel'])==c['different_label']
    assert attached<=edges
    c.update(dict(spaces=len(rooms),adjacent_pairs=len(edges),components=len(elements),
                  detected=len(raw),cad_swing=len(elements)-len(raw),containment=len(contained),
                  unattached_elements=len(elements)-len({v for k,v in contained}),door_pairs=len(attached),
                  text_anchors=len(seen),outside_text=len(audit['outsideText']),
                  suites=len(suites),suite_members=len(owner),nodes=len(nodes)))
    key = trace['key']
    assert key in keys
    return key,c


def main(out):
    assert sorted(f.stem for f in (out/'graphs').glob('*.jsonld'))==sorted(SOURCES)
    with gzip.open(out/'after.json.gz','rt',encoding='utf8') as f:
        scored = json.load(f)
    rows = []
    counts = Counter()
    files = {}
    for n in sorted(SOURCES):
        g = out/'graphs'/(n+'.jsonld')
        assert sha(g)==scored['sha256'][n]
        key,c = inspect(n,out,scored['gt'])
        files[n] = dict(before=SOURCES[n],after=sha(g),evidence=sha(out/'evidence'/(n+'.json')))
        prev = scored['scores']
        assert prev['contour']['per_drawing'][key]['n_sys']==c['spaces']
        assert prev['graph']['per_drawing'][key]['n_pred_edges']==c['adjacent_pairs']
        counts.update(c)
        rows.append((n,c,key))
    assert len({key for n,c,key in rows})==140
    assert counts['spaces']==7449 and counts['adjacent_pairs']==4980
    columns = sorted(counts)
    stats = dict(drawings=len(rows),unchanged_drawings=140,totals=dict(counts),
                 drawings_with={k:sum(c[k]>0 for _,c,_ in rows) for k in columns},
                 without_paired_doors=[n for n,c,_ in rows if not c['paired']])
    print(json.dumps(stats,ensure_ascii=False),flush=True)
    with (out/'per_drawing.csv').open('x',encoding='utf-8-sig',newline='') as fp:
        writer = csv.writer(fp)
        writer.writerow(['drawing','unchanged_space_fields',*columns,'coverage','accuracy','macro_f1','adjacency_f1'])
        for n,c,k in rows:
            z = scored['scores']
            fn = z['function']['per_drawing'][k]
            writer.writerow([n,True,*[c[j] for j in columns],z['contour']['per_drawing'][k]['coverage'],
                             fn['accuracy'],fn['macro_f1'],z['graph']['per_drawing'][k]['f1']])
    save(out/'validation.json',stats)
    save(out/'manifest.json',dict(graphs=files,original_scores=sha(SCORES),
        code={p.name:sha(p) for p in Path(__file__).parent.glob('*.py')}))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=OUT)
    main(parser.parse_args().output)
