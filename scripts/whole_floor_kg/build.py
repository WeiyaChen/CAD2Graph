"""Restore the whole-floor knowledge graph from frozen predictions. No model inference.
Run from CAD2Graph. All coordinates are drawing mm. New output directories only.
"""
import contextlib
import copy
import io
import json
import os
import sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from collections import defaultdict
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
os.chdir(ROOT)
os.environ.update(CAD2GRAPH_SKIP_DOTENV='1', CAD2GRAPH_CONFIG=str(ROOT/'src/config/settings_v3.yaml'),
                  OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
sys.path[:0] = [str(ROOT/p) for p in ('.experiment_deps', '.', 'scripts',
    'output/v3/bench/extended_20261219/assets/post_deps', 'scripts/coverage_v3', 'scripts/accuracy_v3',
    'scripts/accuracy_plus5', 'scripts/tasks_20261221', 'scripts/adjacency_20261221', 'scripts/comparison_r17')]
import numpy as np
import shapely as sh
from shapely.geometry import Point, Polygon, LineString
from extra import restricted, normalized
from inputs import read, sha
from openings import group
from src.enricher.geometry_enricher import GeometryEnricher
from src.enricher.topology_enricher import TopologyEnricher
from src.topology.bot_builder import BotGraphGenerator
import gzip
from shapely.affinity import rotate

B = Path('output/v3/bench')
CACHE = B/'comparison_r17_20261221'
SCORES = CACHE/'scores/graph17_R17.json.gz'
OUT = Path('output/v3/whole_floor_kg')
with gzip.open(SCORES, 'rt', encoding='utf8') as file:
    frozen = json.load(file)
SOURCES = frozen['sha256']
POST = Path(frozen['folder'])
assert len(SOURCES) == 140 and frozen['comparison'] == '>' and frozen['threshold'] == .5
del frozen
if not __debug__:
    raise RuntimeError('Validation requires Python assertions enabled.')


def save(p, obj):
    with p.open('x', encoding='utf8') as f:
        json.dump(obj, f, ensure_ascii=False, allow_nan=False, indent=2)


def ids(node, key):
    return [x['@id'] for x in node.get(key, [])]


def refs(values):
    return [{'@id': v} for v in sorted(values)]


def source(n):
    fn = n+'.jsonld'
    trace = read(CACHE/'trace'/(n+'.json'))
    raw = B/'common/e2e_CDT_SAGEE'/(n+'_raw.jsonld')
    assert trace['sources'][str(POST/fn)] == SOURCES[n]
    for f, expected in trace['sources'].items():
        assert sha(Path(f)) == expected, (n, f)
    assert str(raw) in trace['sources']
    assert str(B/'accuracy70_20261221/prepared'/(n+'.pkl')) in trace['sources']
    base = read(POST/fn)
    elements = [x for x in read(raw)['@graph'] if 'bot:Element' in x['@type']]
    for x in elements:
        x.pop('bot:interfaceOf', None)
    return base, elements, trace


def associate(rooms, ps, elements, d):
    # Call the original geometry-based builder on the final partition. Discard
    # its provisional adjacency and keep only containment and door candidates.
    gen = BotGraphGenerator([], [])
    gen.rooms = [dict(id=i, label='') for i in range(len(ps))]
    gen.room_polys = dict(enumerate(ps))
    gen.components = []
    doors = [x for x in elements if 'beo:Door' in x['@type']]
    assert len(doors) == len(d['doors'])
    for x in doors + [x for x in elements if 'beo:Door' not in x['@type']]:
        typ = next(t[4:] for t in x['@type'] if t.startswith('beo:'))
        w = x['geo:asWKT']
        g = sh.from_wkt(w if isinstance(w,str) else w['@value'])
        if typ == 'Door':
            actual = d['doors'][len(gen.components)]
            assert actual.hausdorff_distance(g) < 1.
            g = actual
        gen.components.append(SimpleNamespace(category=typ, uid=x['@id'], geometry=list(g.exterior.coords)))
        x['props:source'] = 'componentDetector'
    topo = gen._calculate_topology()
    for i, room in enumerate(rooms):
        assert room['@id'] == f'inst:pred_{i}'
    return {i:set(topo['containment'][i]) for i in range(len(ps))}, topo['interfaces'], doors


def native_doors(parts, layer='opening'):
    # Recover the actual swing sector, including a compound CAD path starting
    # or ending with a radial stroke. Use the same jamb/leaf test as openings.
    strokes = [LineString(x) for k,x,c in parts if k == layer and not c]
    walls = [LineString(x) for k,x,c in parts if k == 'wall']
    ot, wt = sh.STRtree(strokes), sh.STRtree(walls)
    seen = []
    for idx,(k,x,c) in enumerate(parts):
        if k != layer or not c or len(x)<6:
            continue
        for arc in (x, x[1:], x[:-1], x[1:-1]):
            if len(arc)<5:
                continue
            a,b,z = arc[0],arc[len(arc)//2],arc[-1]
            try:
                o = np.linalg.solve(2*np.array([a-b,z-b]), [a@a-b@b,z@z-b@b])
            except np.linalg.LinAlgError:
                continue
            r = np.linalg.norm(a-o)
            if not 380<r<1670 or np.max(abs(np.linalg.norm(arc-o,axis=1)-r))>18:
                continue
            if not .8<np.linalg.norm(a-z)/r<1.8:
                continue
            if len(arc)<len(x) and not all(
                np.linalg.norm(p-o)<50 or np.linalg.norm(p-a)<10 or np.linalg.norm(p-z)<10
                for p in (x[0],x[-1])):
                continue
            sector = Polygon([o,*arc])
            if not sector.is_valid or sector.area<.25*r*r:
                continue
            def leaf(v):
                zone = LineString([o,v]).buffer(58,cap_style='flat')
                support = max((strokes[j].intersection(zone).length for j in ot.query(zone,predicate='intersects')), default=0.)
                if (np.linalg.norm(x[0]-o)<50 and np.linalg.norm(v-a)<1) or (
                    np.linalg.norm(x[-1]-o)<50 and np.linalg.norm(v-z)<1):
                    support = r
                jamb = max(0,1-walls[wt.nearest(Point(v))].distance(Point(v))/300) if walls else 0
                return support/r, support/r-.75*jamb
            aa, zz = leaf(a), leaf(z)
            if layer=='wall':
                # A mixed wall layer must show a near-quarter circle and
                # an asymmetric radial leaf stroke, not just a curved wall.
                if not .68 < sector.area/(r*r) < .89 or max(aa[0],zz[0])<.8 or min(aa[0],zz[0])>.45:
                    continue
                v = z if aa[0]>zz[0] else a
            else:
                v = z if aa[1]>zz[1] else a
            mid = (o+v)*.5
            if any(np.linalg.norm(mid-m)<90 for m in seen):
                break
            seen.append(mid)
            e = (v-o)/r
            yield idx, mid, np.array([-e[1],e[0]]), float(r), sector
            break


def sectors(parts, tree):
    seen = []
    for layer in ('opening','wall'):
        for idx,mid,v,r,sector in native_doors(parts,layer):
            if not len(tree.query(Point(mid).buffer(300),predicate='intersects')):
                continue
            if any(np.linalg.norm(mid-m)<90 for m in seen):
                continue
            seen.append(mid)
            yield idx,mid,v,r,sector


def probe(tree, ps, m, v, r):
    # The two opposite perpendicular bands are the frozen access tests.
    hits = []
    for sign in (-1,1):
        band = LineString([m+sign*v*50,m+sign*v*1010]).buffer(min(380,r*.25),cap_style='flat')
        candidates = [(ps[j].intersection(band).area/band.area-.00045*ps[j].distance(Point(m)),int(j))
                      for j in tree.query(band,predicate='intersects')]
        if candidates and max(candidates)[0]>=.11:
            hits.append(max(candidates))
    pair = sorted(set(j for score,j in hits))
    return (sum(score for score,j in hits), pair)


def connect(rooms, ps, tree, elements, d, audit):
    contains, interfaces, doors = associate(rooms, ps, elements, d)
    room_ids = [x['@id'] for x in rooms]
    adjacent = {tuple(sorted((i,room_ids.index(j)))) for i,x in enumerate(rooms)
                for j in ids(x,'bot:adjacentZone')}
    door_tree = sh.STRtree(d['doors'])
    candidates = defaultdict(list)
    for g,door in zip(d['doors'],doors):
        uid = door['@id']
        side = sorted(set(int(i) for i in interfaces.get(uid,[]) if isinstance(i,(int,np.integer))))
        if side:
            candidates[uid].append(('builder',0.,side))
        if g.area<=3e6:
            dims = np.diff(np.array(g.bounds).reshape(2,2),axis=0)[0]
            for axis in range(2):
                if dims[axis]<=1.6*dims[1-axis]:
                    candidates[uid].append(('frame',*probe(tree,ps,np.array(g.centroid.coords[0]),
                                                            np.eye(2)[axis],max(620,dims[1-axis]))))
    for idx,m,v,r,sector in sectors(d['parts'],tree):
        pt = Point(m)
        near = sorted((d['doors'][j].distance(pt),d['doors'][j].centroid.distance(pt),int(j))
                      for j in door_tree.query(pt.buffer(180),predicate='intersects')
                      if d['doors'][j].centroid.distance(pt)<max(750,r))
        if near:
            door = doors[near[0][-1]]
            door.setdefault('props:swingParts',[]).append(idx)
        else:
            door = {'@id':f'inst:Swing_{idx}', '@type':['bot:Element','beo:Door'],
                    'rdfs:label':'swing door', 'props:source':'cadSwing', 'props:swingParts':[idx],
                    'geo:asWKT':{'@type':'geo:wktLiteral','@value':sector.wkt},
                    'props:leafRadiusMM':round(r,3),'props:sourceLayerGroup':d['parts'][idx][0]}
            elements.append(door)
            doors.append(door)
        candidates[door['@id']].append(('swing',*probe(tree,ps,m,v,r)))
    for door in doors:
        uid = door['@id']
        valid = []
        sides = set()
        conflict = False
        for kind,score,pair in candidates[uid]:
            if len(pair)==1:
                sides.update(pair)
            if len(pair)==2 and (kind=='builder' or score>=.76):
                if tuple(pair) in adjacent:
                    valid.append(({'swing':3,'builder':2,'frame':1}[kind],score,pair,kind))
                else:
                    conflict = True
        if valid:
            _,_,pair,kind = max(valid)
            door['bot:interfaceOf'] = refs(room_ids[j] for j in pair)
            door['props:connectionStatus'] = 'paired'
            door['props:connectionBasis'] = kind
            for i,values in contains.items():
                if i in pair:
                    values.add(uid)
                else:
                    values.discard(uid)
        else:
            door['bot:interfaceOf'] = []
            if len(sides)==1 and not conflict:
                contains[next(iter(sides))].add(uid)
            status = 'conflict' if conflict else 'singleSide' if len(sides)==1 else 'unresolved'
            door['props:connectionStatus'] = status
        audit['doors'][uid] = candidates[uid]
    for i,room in enumerate(rooms):
        room['bot:containsElement'] = refs(contains[i])


def anchors(rooms, ps, tree, notes, audit):
    # Preserve observed text and its coordinate. A text observation may differ
    # from the predicted function. It is evidence and never overwrites a type.
    seen = set()
    for row in notes:
        norm = normalized({'notes':[row]})
        if not norm:
            continue
        k,pt = norm[0]
        key = (row[2],k,pt.x,pt.y)
        if key in seen:
            continue
        seen.add(key)
        matches = [int(j) for j in tree.query(pt,predicate='within')]
        if not matches:
            audit['outsideText'].append(key)
            continue
        i = min(matches,key=lambda j:(('bldg:'+group(k)) not in rooms[j]['@type'],ps[j].area,j))
        room = rooms[i]
        coords = list(row[1])
        item = dict(raw_text=row[2],std_label='bldg:'+k,coordinates=coords)
        room['props:textAnchors'].append(item)
        if 'bldg:'+group(k) in room['@type'] and 'props:roomLabel' not in room:
            room.update({'props:roomLabel':row[2],'props:labelCoordinates':coords})
        if 'bldg:'+group(k) not in room['@type']:
            audit['differentLabel'].append((i,key))


def corridor_width(poly):
    # In the frame of the minimum rotated rectangle, sample an interior
    # lattice. At each point measure only the two connected chords containing
    # it, not a span across a notch or a hole. Return a typical local width.
    a,b = list(poly.minimum_rotated_rectangle.exterior.coords)[:2]
    theta = np.arctan2(b[1]-a[1], b[0]-a[0])
    p = rotate(poly,-theta,use_radians=True)
    x0,y0,x1,y1 = p.bounds
    x,y = [(np.arange(17)+.5)*(hi-lo)/17+lo for lo,hi in [(x0,x1),(y0,y1)]]
    xx,yy = np.meshgrid(x,y)
    inside = sh.contains_xy(p,xx,yy)
    rings = [np.array(r.coords) for r in [p.exterior,*p.interiors]]
    ends = np.vstack([r[1:] for r in rings])
    starts = np.vstack([r[:-1] for r in rings])
    sizes = np.full((2,17,17),np.inf)
    for axis,coords in enumerate((y,x)):
        for i,c in enumerate(coords):
            # Half-open ray crossings avoid double counting vertices.
            t = 1-axis
            mask = (starts[:,t]>c) != (ends[:,t]>c)
            a,b = starts[mask],ends[mask]
            cuts = np.sort(a[:,axis]+(b[:,axis]-a[:,axis])*(c-a[:,t])/(b[:,t]-a[:,t]))
            for lo,hi in cuts.reshape(-1,2):
                if axis==0:
                    sizes[0,i,(x>lo)&(x<hi)] = hi-lo
                else:
                    sizes[1,(y>lo)&(y<hi),i] = hi-lo
    spans = sizes.min(axis=0)[inside & np.isfinite(sizes).all(axis=0)]
    assert len(spans) and np.isfinite(spans).all() and min(spans)>0
    return round(float(np.median(spans))/1000,3)


def enrich(graph, rooms, ps, elements):
    GeometryEnricher(graph).enrich()
    for room,poly in zip(rooms,ps):
        if not room.get('props:hasArea'):
            room['props:hasArea'] = poly.area/1e6
        if 'bldg:Corridor' in room['@type']:
            room['props:boundaryGapM'] = room.get('props:clearWidth')
            room['props:clearWidth'] = corridor_width(poly)
            room['props:widthBasis'] = 'medianShorterChord'
            if room['props:clearWidth']<.3:
                room['props:widthStatus'] = 'checkBoundary'
    for node in elements:
        wkt = node['geo:asWKT']
        geom = sh.from_wkt(wkt['@value'])
        if not geom.is_valid:
            # Some detector envelopes have two distinct coordinates and no
            # thickness. Keep the exact segment instead of inventing a width.
            line = sh.make_valid(geom)
            assert geom.area==0 and line.geom_type=='LineString' and line.length>0
            wkt['@value'] = sh.to_wkt(line,rounding_precision=-1)
            node['props:geometryBasis'] = 'linearSymbol'
        if node['props:source']=='cadSwing':
            node['props:clearWidth'] = round(node['props:leafRadiusMM']/1000,3)
    topo = TopologyEnricher(graph)
    topo.doors_cache = {k:v for k,v in topo.doors_cache.items() if v['bot:interfaceOf']}
    original = [r['@type'].copy() for r in rooms]
    topo.execute_enrichment()
    for typ,room in zip(original,rooms):
        extra = sorted(set(room['@type'])-set(typ))
        if extra:
            room['props:corridorSubtypes'] = extra
        room['@type'] = typ


def make(args):
    n, out = args
    original, elements, trace = source(n)
    graph = copy.deepcopy(original)
    graph['@context'].update({'raw_text':'props:rawText','std_label':'props:standardLabel',
          'coordinates':{'@id':'props:coordinates','@container':'@list'},
          'props:labelCoordinates':{'@id':graph['@context']['props']+'labelCoordinates','@container':'@list'}})
    rooms = list(graph['@graph'])
    ps = [sh.from_wkt(x['geo:asWKT']) for x in rooms]
    assert all(p.is_valid and p.area>0 for p in ps)
    for room in rooms:
        room['props:textAnchors'] = []
    tree = sh.STRtree(ps)
    d = restricted(n)
    audit = dict(sources=trace['sources'],doors={},outsideText=[],differentLabel=[])
    with contextlib.redirect_stdout(io.StringIO()):
        connect(rooms,ps,tree,elements,d,audit)
        anchors(rooms,ps,tree,d['notes'],audit)
        graph['@graph'].extend(elements)
        enrich(graph,rooms,ps,elements)
    for ref,room in zip(original['@graph'],rooms):
        assert all(room[k]==v for k,v in ref.items())
    save(out/'graphs'/(n+'.jsonld'),graph)
    save(out/'evidence'/(n+'.json'),audit)
    return n


if __name__=='__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers',type=int,default=4)
    parser.add_argument('--output',type=Path,default=OUT)
    opts = parser.parse_args()
    OUT = opts.output
    OUT.mkdir(parents=True,exist_ok=False)
    (OUT/'graphs').mkdir()
    (OUT/'evidence').mkdir()
    with ProcessPoolExecutor(opts.workers) as pool:
        for i,n in enumerate(pool.map(make, [(n,OUT) for n in sorted(SOURCES)]),1):
            if i%10==0:
                print(i,n,flush=True)
