"""Read the completed run, check all fields, and collect only final graphs for the evaluator."""
from pathlib import Path
from collections import Counter
import csv
import hashlib
import json
import sys
import xml.etree.ElementTree as ET
import shapely as sh

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from src.enricher.geometry_enricher import GeometryEnricher
from src.utils import kg_browser


def verify(root,out):
    previous=Path('output/v3/whole_floor_kg')
    old_hash=json.loads((previous/'manifest.json').read_text('utf8'))['graphs']
    dest=out/'graphs'
    dest.mkdir(parents=True,exist_ok=False)
    assert len(old_hash)==140
    totals=Counter()
    rows=[]
    for n,record in old_hash.items():
        name=n+'.jsonld'
        old=(previous/'graphs'/name).read_bytes()
        assert hashlib.sha256(old).hexdigest()==record['after']
        expected=json.loads(old)
        payload=(root/'graphs'/name).read_bytes()
        actual=json.loads(payload)
        stats=Counter()
        geometry=GeometryEnricher({})
        for node in expected['@graph']:
            if 'bot:Space' in node['@type']:
                node['geo:asWKT']={'@type':'geo:wktLiteral','@value':node['geo:asWKT']}
            if 'bldg:Corridor' in node['@type']:
                original=geometry._get_corridor_clear_width(sh.from_wkt(node['geo:asWKT']['@value']))
                assert original==node.pop('props:boundaryGapM')
                node['props:typicalWidth']=node['props:clearWidth']
                node['props:clearWidth']=original
                node.pop('props:widthBasis')
                node.pop('props:widthStatus',None)
                stats['corridors']+=1
                stats['different_widths']+=original!=node['props:typicalWidth']
                stats['zero_legacy']+=original==0
        assert actual==expected,n
        ids={x['@id'] for x in actual['@graph'] if x.get('props:geometryBasis')=='linearSymbol'}
        nodes,_=kg_browser.extract_graph(actual)
        assert ids<={v['id'] for v in nodes}
        svg=ET.fromstring(kg_browser.suite_svg_plan(kg_browser.extract_membership(actual)))
        lines=svg.findall('polyline')
        assert {p.attrib['data-element'] for p in lines}==ids
        assert all(len(set(p.attrib['points'].split()))>=2 for p in lines)
        stats['line_symbols']=len(lines)
        stats['line_drawings']=int(bool(lines))
        stats['drawings']=1
        totals.update(stats)
        rows.append((n,stats,hashlib.sha256(payload).hexdigest()))
        (dest/name).write_bytes(payload)
    assert totals['line_symbols']==147 and totals['corridors']==1079
    keys=sorted(totals)
    with (out/'compatibility.csv').open('x',encoding='utf-8-sig',newline='') as fp:
        w=csv.writer(fp)
        w.writerow(['drawing',*keys,'equal_after_wkt_wrapper_and_width_check','sha256'])
        for n,c,h in rows:
            w.writerow([n,*[c[k] for k in keys],True,h])
    print(totals)

if __name__=='__main__':
    verify(Path(sys.argv[1]),Path(sys.argv[2]))
