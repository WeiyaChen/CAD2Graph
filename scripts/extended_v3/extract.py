"""Native outputs to room polygons. All coordinates are returned in the v3 drawing frame."""
from collections import Counter
from pathlib import Path
from itertools import combinations
import re,json,math
import numpy as np
from PIL import Image
from shapely.geometry import LineString,Polygon
from shapely.ops import polygonize,unary_union
from src.vlm.media import CoordinateFrame
BASE=Path('output/v3/bench/extended_20261219')
LABELS={'livingroom':'LivingRoom','kitchen':'Kitchen','bedroom':'Bedroom','bathroom':'Bathroom',
        'restroom':'Bathroom','bath':'Bathroom','toilet':'Bathroom','wc':'Bathroom','balcony':'Balcony',
        'corridor':'Corridor','hallway':'Corridor','diningroom':'DiningRoom','dining':'DiningRoom',
        'closet':'Cloakroom','cloakroom':'Cloakroom','storage':'StorageRoom','storageroom':'StorageRoom',
        'stairs':'Stairwell','stairwell':'Stairwell','study':'StudyRoom','studyroom':'StudyRoom',
        'garden':'Garden','elevatorshaft':'ElevatorShaft','equipmentroom':'EquipmentRoom'}
# Preserve merged R3D labels as out-of-taxonomy instead of selecting a constituent from GT.
DFP={1:'closet',2:'bathroom',3:'living_kitchen_dining',4:'bedroom',5:'hall',6:'balcony'}
def name(label):
    return LABELS.get(re.sub('[^a-z0-9]','',str(label).lower()),'Unmapped')
def post_dfp(r,b):
    """TF2DeepFloorplan close, fill holes and majority vote. Replace iterative reconstruction
    by equivalent 4-connected binary hole filling; vote with per-region histograms."""
    import cv2
    from scipy import ndimage as ndi
    def close(x):
        for a in ([1,0,0,0,1],[1,1,0,1,1]):
            k=np.zeros((5,5),np.uint8)
            k[2,:]=a
            for kernel in (k,k.T): x=cv2.morphologyEx(x,cv2.MORPH_CLOSE,kernel)
        return x
    walls=close((b>0).astype('uint8'))
    inside=ndi.binary_fill_holes((walls>0)|(r>0))
    regions,n=ndi.label(1-walls)
    hist=np.bincount((regions*9+r).ravel(),minlength=(n+1)*9).reshape(-1,9)
    hist[:,0]=0
    vote=hist.argmax(1).astype(np.uint8)
    vote[0]=0
    for k,(y,x) in enumerate(ndi.find_objects(regions),1):
        if (x.stop-x.start-1)*(y.stop-y.start-1)<100: vote[k]=0
    result=vote[regions]
    result[(~inside)|(close(b)!=0)]=0
    return result
def deep(path,frame):
    from rasterio.features import shapes
    from shapely.geometry import shape
    raw=np.asarray(Image.open(path))
    assert list(raw.shape[1::-1])==frame['size']
    r=post_dfp(raw[:,:,0],raw[:,:,1])
    h,w=r.shape
    rooms=[]
    cells=0
    def norm(coords): return (np.asarray(coords)/[w,h]).tolist()
    for geo,label in shapes(r,mask=r>0,connectivity=4):
        g=shape(geo)
        if not g.is_valid: g=g.buffer(0)
        parts=[g] if g.geom_type=='Polygon' else list(g.geoms)
        for piece in parts:
            cells+=piece.area
            rooms.append((DFP.get(int(label),'unused'),norm(piece.exterior.coords),
                          [norm(interior.coords) for interior in piece.interiors]))
    assert cells==np.count_nonzero(r)
    return rooms,{'classes':np.unique(raw[:,:,0]).tolist(),'mask_pixels':int(cells)}
def raster(path,frame):
    d=json.loads(path.read_text())
    w,h=frame['size']
    s=512/max(w,h)
    sizes=np.array([int(w*s),int(h*s)])
    offset=(512-sizes)//2
    rooms=[(room['label'],((np.array(room['polygon'])-offset)/sizes).tolist(),[]) for room in d['rooms']]
    return rooms,dict(error=d.get('error'),edges=len(d.get('wall_edges',[])),iterations=d.get('iterations'))
def vlm(path,frame):
    data=json.loads(path.read_text('utf8'))
    assert data['image_hash']==frame['image_sha256']
    raw=data['raw']
    info={'tokens':data['tokens'],'valid_json':False,'bad_refs':0,'open':0}
    try: d=json.loads(raw[raw.index('{'):raw.rindex('}')+1])
    except ValueError: return [],info
    if not isinstance(d,dict) or not all(isinstance(d.get(k),list) for k in ('walls','rooms')): return [],info
    info.update(valid_json=True,walls=len(d['walls']),raw_rooms=len(d['rooms']))
    lengths=np.array(frame['size'])*1024/max(frame['size'])
    lookup={}
    widths={}
    info['wall_envelope_closures']=0
    for entry in d['walls']:
        try:
            wid=str(entry['id'])
            points=np.array([entry['start'],entry['end']],dtype=float)
            if points.shape!=(2,2) or not np.isfinite(points).all(): continue
            line=LineString(points)
            width=float(entry.get('thickness',0))
            widths[wid]=width if math.isfinite(width) and width>0 else 0
            if line.length>0: lookup[wid]=line if wid not in lookup else None
        except (KeyError,TypeError,ValueError): continue
    rooms=[]
    for room in d['rooms']:
        if not isinstance(room,dict) or not isinstance(room.get('walls'),list):
            info['bad_refs']+=1
            continue
        ids=list(dict.fromkeys(str(v) for v in room['walls']))
        lines=[lookup.get(wid) for wid in ids]
        if len(lines)<3 or None in lines:
            info['bad_refs']+=1
            continue
        faces=list(polygonize(unary_union(lines)))
        # The training SVG decoder stores wall centerlines, whose endpoints
        # need not intersect at corners. If no centerline loop exists, accept
        # one bounded interior of the union of the referenced wall footprints.
        # This uses predicted thickness only. Do not snap or invent lines.
        if not faces and all(widths[k]>0 for k in ids):
            union=unary_union([line.buffer(widths[k]/2,cap_style=2) for k,line in zip(ids,lines)])
            parts=[union] if union.geom_type=='Polygon' else list(union.geoms)
            faces=[Polygon(h) for part in parts for h in part.interiors]
            if len(faces)==1: info['wall_envelope_closures']+=1
        if len(faces)!=1:
            info['open']+=1
            continue
        rooms.append((str(room.get('label','unknown')),(np.array(faces[0].exterior.coords)/lengths).tolist(),[]))
    return rooms,info
def convert(method,meta):
    stub=Path(meta['image']).stem
    f=BASE/(method+'_raw')/(stub+('.png' if method=='dfp' else '.json'))
    rooms,diag={'dfp':deep,'r2g':raster,'vlm':vlm}[method](f,meta)
    frame=CoordinateFrame('svg',*meta['cropped_view'],scale=meta['scale'],drawing_y_reference=meta['drawing_y_reference'])
    def transform(ring): return [frame.normalized_to_world(xy) for xy in ring]
    nodes=[]
    polys=[]
    diag.update(candidates=len(rooms),invalid=0,repaired=0)
    for label,ring,holes in rooms:
        p=Polygon(transform(ring),[transform(h) for h in holes])
        if not p.is_valid:
            p=p.buffer(0)
            diag['repaired']+=1
        if p.geom_type!='Polygon' or p.is_empty or p.area<=0 or not math.isfinite(p.area):
            diag['invalid']+=1
            continue
        polys.append(p)
        nodes.append({'@id':f'inst:{method}_{len(polys)}','@type':['bot:Space','bldg:'+name(label)],
                      'geo:asWKT':p.wkt,'props:rawLabel':label,'bot:adjacentZone':[]})
    if method=='dfp':
        area=sum(p.area for p in polys)
        expected=diag['mask_pixels']*frame.view_width*frame.view_height/frame.scale**2/np.prod(meta['size'])
        assert math.isclose(area,expected,rel_tol=1e-8,abs_tol=1e-5),(stub,area,expected)
        diag['pixel_equivalent_error']=abs(area-expected)*diag['mask_pixels']/max(expected,1e-12)
    # Wall centerline cycles can provide room contact. Separated DFP masks
    # with no door/window distinction do not define a room graph.
    if method!='dfp':
        for i,j in combinations(range(len(polys)),2):
            if polys[i].intersects(polys[j]):
                for a,b in [(i,j),(j,i)]: nodes[a]['bot:adjacentZone'].append({'@id':nodes[b]['@id']})
    diag.update(valid=len(nodes),labels=Counter(t['props:rawLabel'] for t in nodes))
    return {'@graph':nodes},diag,f
