"""Build paired DXFs and acceptance reports. No split or experiment is run."""
from pathlib import Path
import sys as _layout_sys
_layout_sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from scripts.dataset.layout import DATA_ROOT, PROJECT_ROOT, WORKSPACE_ROOT, resolve_source
from collections import Counter, defaultdict
import concurrent.futures as cf
import csv, hashlib, itertools, json, math, sys
import ezdxf
from shapely.geometry import Polygon, mapping
from shapely.validation import explain_validity
from audit_dataset import ROOT, BASE, write_json, is_gt, room_points

sys.path.insert(0,str(BASE/'CAD2Graph'))
from src.config.gt_constants import LAYER_SEMANTIC_MAP, DOOR_LAYERS, FUNCTIONAL_ELEMENT_MAP

# Dataset-level aliases preserve the original layer and record the coarser semantics.
# No CAD2Graph runtime/config file is changed.
ALIASES = {
    'GT_公共走道': {'semantic':'PublicCorridor','reason':'公共走道 = public corridor'},
    'GT_公共过道': {'semantic':'PublicCorridor','reason':'公共过道 = public corridor'},
    'GT_公区走道': {'semantic':'PublicCorridor','reason':'公区走道 = public-area corridor'},
    'GT_储藏室': {'semantic':'StorageRoom','reason':'储藏室 = 储藏间 = storage room'},
    'GT_水电机房': {'semantic':'EquipmentRoom','reason':'Combined water/electrical service room; keep combined, do not infer WaterRoom vs ElectricalRoom'},
}

def semantic(layer):
    key=layer.upper()
    if key in LAYER_SEMANTIC_MAP:
        return LAYER_SEMANTIC_MAP[key]
    return ALIASES.get(key,{}).get('semantic','Unknown')

def load(p):
    return json.loads(Path(p).read_text(encoding='utf-8'))

def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def annotated_name(r):
    if r['kind']=='legacy_revision':
        family,idx=r['family_units_per_core_from_filename'],r['source_index']
        return f'{family}suite_annotated ({idx}).dxf'
    return r['drawing_id']+'_annotated.dxf'

def build_pair(r):
    key=r['drawing_id']
    doc=ezdxf.readfile(ROOT/r['converted_dxf'])
    # Only DXF structural reference fixes from ezdxf; never buffer/reshape GT.
    audit=doc.audit()
    if audit.errors:
        return {'drawing_id':key,'status':'failed','reason':'unresolved DXF audit errors'}
    annotated=ROOT/'annotated'/annotated_name(r)
    raw=ROOT/'raw'/(key+'.dxf')
    annotated.parent.mkdir(exist_ok=True);raw.parent.mkdir(exist_ok=True)
    features=[]
    diagnostics=[]
    for e in doc.modelspace():
        l=e.dxf.layer.upper()
        if not is_gt(l) or l in DOOR_LAYERS or l in FUNCTIONAL_ELEMENT_MAP:
            continue
        pts=room_points(e)
        geom=None
        diag={'handle':e.dxf.handle,'closure_gap':None,'valid_after_integer_rounding':False,
              'area_after_integer_rounding':0,'integer_rounding_issue':'Insufficient vertices'}
        if len(pts)>=3:
            poly=Polygon(pts)
            geom=mapping(poly)
            snapped=Polygon([(round(x),round(y)) for x,y in pts])
            diag.update(closure_gap=math.dist(pts[0],pts[-1]),
                valid_after_integer_rounding=bool(snapped.is_valid and snapped.area>0),
                area_after_integer_rounding=snapped.area,
                integer_rounding_issue='' if snapped.is_valid and snapped.area>0 else explain_validity(snapped))
            if not poly.is_valid:
                fixed=poly.buffer(0)
                diag['buffer0_area_relative_change']=abs(fixed.area-poly.area)/max(poly.area,1e-12)
        diagnostics.append(diag)
        features.append({'type':'Feature','id':e.dxf.handle,
            'properties':{'source_layer':e.dxf.layer,'semantic':semantic(l),'source_handle':e.dxf.handle,
                          'valid':bool(geom is not None and poly.is_valid and poly.area>0),**diag},
            'geometry':geom})
    write_json(ROOT/'annotations'/f'{key}.geojson',{'type':'FeatureCollection',
        'coordinate_system':'Original CAD coordinates; units retained from DXF, not assumed geographic',
        'features':features})
    before=len(doc.modelspace())
    doc.saveas(annotated)
    removed=Counter()
    for block in doc.blocks:
        for e in list(block):
            if is_gt(e.dxf.layer):
                removed[e.dxf.layer]+=1
                block.delete_entity(e)
            elif e.dxftype()=='INSERT':
                # Attributes live attached to INSERTs, outside ordinary block iteration.
                for a in list(e.attribs):
                    if is_gt(a.dxf.layer):
                        removed[a.dxf.layer]+=1
                        e.delete_attrib(a.dxf.tag)
    # Remove empty GT layer definitions as well; model, paper, nested blocks covered.
    for layer in list(doc.layers):
        if is_gt(layer.dxf.name):
            doc.layers.remove(layer.dxf.name)
    raw_count=len(doc.modelspace())
    doc.saveas(raw)
    # Actual saved output must be readable and free of annotations.
    check=ezdxf.readfile(raw)
    leaked=[e.dxf.handle for b in check.blocks for e in b if is_gt(e.dxf.layer)]
    check_ann=ezdxf.readfile(annotated)
    raw_audit=check.audit(); ann_audit=check_ann.audit()
    return {'drawing_id':key,'status':'ok' if not leaked and not raw_audit.errors and not ann_audit.errors else 'failed',
        'raw_path':str(raw.relative_to(ROOT)),'annotated_path':str(annotated.relative_to(ROOT)),
        'raw_sha256':sha(raw),'annotated_sha256':sha(annotated),
        'annotated_model_entities':before,'raw_model_entities':raw_count,
        'removed_gt_entities_all_blocks':sum(removed.values()),'removed_by_layer':dict(removed),
        'saved_raw_gt_entities':len(leaked),'structural_fixes_applied':len(audit.fixes),
        'saved_raw_audit_errors':len(raw_audit.errors),'saved_annotated_audit_errors':len(ann_audit.errors),
        'saved_raw_audit_fixes':len(raw_audit.fixes),'saved_annotated_audit_fixes':len(ann_audit.fixes),
        'room_diagnostics':diagnostics}


def geometry_set(a):
    return set(tuple(s) for s in load(ROOT/a['geometry_cache']))

def geometry_similarity(a,b):
    sa,sb=geometry_set(a),geometry_set(b)
    common=len(sa&sb)
    return {'same_translation_normalized_linework':a.get('geometry_signature')==b.get('geometry_signature'),
        'same_absolute_linework':a.get('absolute_geometry_signature')==b.get('absolute_geometry_signature'),
        'segment_set_jaccard':common/len(sa|sb) if sa|sb else 0,
        'left_segment_coverage':common/len(sa) if sa else 0,
        'right_segment_coverage':common/len(sb) if sb else 0}

def comparisons(audits,manifest):
    bypath={Path(a['path']).as_posix():a for a in audits}
    rows=[]
    for r in manifest:
        if r['kind']!='legacy_revision': continue
        key=r['drawing_id']; ann=annotated_name(r)
        revised=bypath[Path(r['converted_dxf']).as_posix()]
        old=bypath[f'sources/legacy/experiment_baseline/annotated/{ann}']
        original=bypath[f'sources/legacy/original_dataset/annotated/{ann}']
        oldraw=bypath[f'sources/legacy/experiment_baseline/raw/{key}.dxf']
        origraw=bypath[f'sources/legacy/original_dataset/raw/{key}.dxf']
        rows.append({'drawing_id':key,'rooms_experiment_baseline':old['room_count'],
            'rooms_original_dataset':original['room_count'],'rooms_revision':revised['room_count'],
            'invalid_rooms_revision':revised['invalid_rooms'],
            'revision_vs_experiment_raw':geometry_similarity(revised,oldraw),
            'revision_vs_experiment_annotated':geometry_similarity(revised,old),
            'original_vs_experiment_raw':geometry_similarity(origraw,oldraw),
            'original_vs_experiment_annotated':geometry_similarity(original,old),
            'baseline_raw_bbox':oldraw['geometry_bbox'],'revision_raw_bbox':revised['geometry_bbox']})
    write_json(ROOT/'reports/legacy_comparison.json',rows)
    return rows

def duplicates(audits,manifest):
    bypath={Path(a['path']).as_posix():a for a in audits}
    candidates={r['drawing_id']:bypath[Path(r['converted_dxf']).as_posix()] for r in manifest}
    groups=defaultdict(list)
    for key,a in candidates.items():
        groups[a['geometry_signature']].append(key)
    exact=[g for g in groups.values() if len(g)>1]
    sets={k:geometry_set(a) for k,a in candidates.items()}
    # Inverted segment index counts intersections without 9,730 large set scans.
    inverted=defaultdict(list)
    for key,s in sets.items():
        for seg in s: inverted[seg].append(key)
    common=Counter()
    for keys in inverted.values():
        for pair in itertools.combinations(sorted(keys),2): common[pair]+=1
    near=[]
    for (ka,kb),n in common.items():
        union=len(sets[ka])+len(sets[kb])-n
        score=n/union if union else 0
        containment=n/min(len(sets[ka]),len(sets[kb])) if sets[ka] and sets[kb] else 0
        if score>=0.60 or (containment>=0.85 and score>=0.30):
            near.append({'left':ka,'right':kb,'segment_set_jaccard':score,
                         'smaller_drawing_coverage':containment,
                         'same_signature':candidates[ka]['geometry_signature']==candidates[kb]['geometry_signature']})
    near.sort(key=lambda r:-r['segment_set_jaccard'])
    report={'method':'2-D non-GT primitive linework, curves flattened at 2 drawing units, coordinates rounded to 0.001, translation normalized; text/hatch/dimensions excluded. Candidate review, not proof of source independence. No rotation/scale registration.',
        'same_linework_groups':exact,'near_duplicate_candidates':near,
        'policy':'Keep every source and annotation version. Flag common linework for grouped review before any split.'}
    write_json(ROOT/'reports/duplicates.json',report)
    return report

def inventory_csv(rows,p):
    p.parent.mkdir(exist_ok=True,parents=True)
    fields=list(dict.fromkeys(k for row in rows for k in row))
    with p.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)

def make_report(manifest,audits,pairs,comparison,dups):
    bypath={Path(a['path']).as_posix():a for a in audits}
    pairmap={p['drawing_id']:p for p in pairs}
    door_report=load(ROOT/'reports/door_audit.json') if (ROOT/'reports/door_audit.json').exists() else {'issues':[],'summary':{}}
    door_problems=Counter(x['drawing_id'] for x in door_report['issues'])
    inventory_csv([{
        'drawing_id':c['drawing_id'],
        'rooms_experiment_baseline':c['rooms_experiment_baseline'],
        'rooms_original_dataset':c['rooms_original_dataset'],
        'rooms_revision':c['rooms_revision'],
        'invalid_rooms_revision_native_precision':c['invalid_rooms_revision'],
        'revision_vs_experiment_raw_same_linework':c['revision_vs_experiment_raw']['same_absolute_linework'],
        'revision_vs_experiment_raw_segment_jaccard':c['revision_vs_experiment_raw']['segment_set_jaccard'],
        'old_dataset_vs_experiment_raw_same_linework':c['original_vs_experiment_raw']['same_absolute_linework'],
        'old_dataset_vs_experiment_annotated_same_linework':c['original_vs_experiment_annotated']['same_absolute_linework'],
    } for c in comparison],ROOT/'reports/legacy_comparison.csv')
    inventory_csv(dups['near_duplicate_candidates'],ROOT/'reports/duplicate_candidates.csv')
    dup_ids={x for g in dups['same_linework_groups'] for x in g}
    near_ids={r[k] for r in dups['near_duplicate_candidates'] for k in ['left','right']}
    rows=[];problems=[];counts=Counter(); layers=Counter();units=Counter()
    for r in manifest:
        a=bypath[Path(r['converted_dxf']).as_posix()];p=pairmap[r['drawing_id']]
        diagnostics={x['handle']:x for x in p.get('room_diagnostics',[])}
        for room in a['rooms']:
            room.update(diagnostics.get(room['handle'],{}))
        notes=[]
        if p['status']!='ok':notes.append('pair_build_failed')
        if not a['room_count']:notes.append('no_room_annotations')
        if a['invalid_rooms']:notes.append('invalid_room_polygons')
        if a['open_rooms']:notes.append('open_room_polylines')
        if door_problems[r['drawing_id']]:notes.append('door_geometry_width_compatibility')
        room_bounds=[room['bbox'] for room in a['rooms'] if room.get('bbox')]
        extent_diagnostic={}
        if room_bounds and a.get('geometry_bbox'):
            gtbox=[min(b[0] for b in room_bounds),min(b[1] for b in room_bounds),max(b[2] for b in room_bounds),max(b[3] for b in room_bounds)]
            rawbox=a['geometry_bbox']
            ratios=[(rawbox[2]-rawbox[0])/max(gtbox[2]-gtbox[0],1),(rawbox[3]-rawbox[1])/max(gtbox[3]-gtbox[1],1)]
            extent_diagnostic={'room_annotation_bbox':gtbox,'non_gt_geometry_bbox':rawbox,'raw_to_gt_width_ratio':ratios[0],'raw_to_gt_height_ratio':ratios[1]}
            if max(ratios)>2.0:notes.append('large_geometry_extent_outside_annotated_plan')
        unmapped={l:n for l,n in a['unknown_gt_layers'].items() if semantic(l)=='Unknown'}
        if unmapped:notes.append('unmapped_gt_layers')
        if r['drawing_id'] in dup_ids:notes.append('same_linework_other_source')
        elif r['drawing_id'] in near_ids:notes.append('near_duplicate_candidate')
        if any(x.get('has_bulge') for x in a['rooms']):notes.append('bulged_room_polyline')
        if a['gt_entities_all_blocks']!=a['gt_entities_modelspace']:notes.append('gt_in_blocks_or_paperspace')
        r.update(raw_path=p.get('raw_path',''),annotated_path=p.get('annotated_path',''),
            raw_sha256=p.get('raw_sha256',''),annotated_sha256=p.get('annotated_sha256',''),
            room_count=a['room_count'],invalid_room_count=a['invalid_rooms'],open_room_count=a['open_rooms'],
            insunits=a['insunits'],quality_flags=notes,
            extent_diagnostic=extent_diagnostic,
            invalid_after_integer_rounding=sum(not x['valid_after_integer_rounding'] for x in diagnostics.values()),
            open_with_gap_gt_1=sum(not room['explicitly_closed'] and (room.get('closure_gap') or 0)>1 for room in a['rooms']),
            door_width_compatibility_issues=door_problems[r['drawing_id']],
            acceptance='needs_review' if notes else 'automated_checks_passed',split='')
        counts[r['acceptance']]+=1;units[a['insunits']]+=1
        for room in a['rooms']:counts['rooms']+=1;layers[semantic(room['layer'])]+=1
        for room in a['rooms']:
            if not room['valid'] or not room['explicitly_closed'] or semantic(room['layer'])=='Unknown' or room.get('has_bulge'):
                problems.append({'drawing_id':r['drawing_id'],**room,'semantic_v2':semantic(room['layer'])})
        rows.append({k:(';'.join(v) if isinstance(v,list) else v) for k,v in r.items()})
    write_json(ROOT/'metadata/manifest.json',manifest)
    inventory_csv(rows,ROOT/'metadata/manifest.csv')
    write_json(ROOT/'reports/room_issues.json',problems)
    inventory_csv([{k:v for k,v in p.items() if k not in {'bbox','buffer0_result'}} for p in problems],ROOT/'reports/room_issues.csv')
    priority=[p for p in problems if not p.get('valid_after_integer_rounding',False) or p['semantic_v2']=='Unknown' or p.get('has_bulge')]
    write_json(ROOT/'reports/priority_room_issues.json',priority)
    inventory_csv([{k:v for k,v in p.items() if k not in {'bbox','buffer0_result'}} for p in priority],ROOT/'reports/priority_room_issues.csv')
    alias_map={'current_code':LAYER_SEMANTIC_MAP,'dataset_additions':ALIASES,
               'policy':'Original layer names retained. Dataset additions exist only in metadata/GeoJSON; CAD2Graph runtime mapping is unchanged. EquipmentRoom keeps combined equipment-room semantics.'}
    write_json(ROOT/'metadata/layer_semantics.json',alias_map)
    summary={'drawings':len(manifest),'revised_legacy':sum(r['kind']=='legacy_revision' for r in manifest),
             'candidate_new':sum(r['kind']=='candidate_new' for r in manifest),
             'pair_build_ok':sum(p['status']=='ok' for p in pairs),'status_counts':dict(counts),
             'insunits_counts':dict(units),'room_semantics':dict(layers),
             'drawings_with_invalid_rooms':sum(r['invalid_room_count']>0 for r in manifest),
             'invalid_room_polygons':sum(r['invalid_room_count'] for r in manifest),
             'drawings_with_open_rooms':sum(r['open_room_count']>0 for r in manifest),
             'open_room_polylines':sum(r['open_room_count'] for r in manifest),
             'invalid_after_integer_rounding':sum(r['invalid_after_integer_rounding'] for r in manifest),
             'drawings_invalid_after_integer_rounding':sum(r['invalid_after_integer_rounding']>0 for r in manifest),
             'open_with_gap_gt_1':sum(r['open_with_gap_gt_1'] for r in manifest),
             'drawings_large_geometry_extent':sum('large_geometry_extent_outside_annotated_plan' in r['quality_flags'] for r in manifest),
             'door_audit':door_report['summary'],
             'same_linework_groups':dups['same_linework_groups'],
             'near_duplicate_pairs':len(dups['near_duplicate_candidates']),
             'split_created':False,'experiment_started':False,
             'legacy_6suite_5':next(c for c in comparison if c['drawing_id']=='6suite (5)')}
    write_json(ROOT/'reports/acceptance_summary.json',summary)
    print(json.dumps(summary,ensure_ascii=True),flush=True)
    return summary

if __name__=='__main__':
    manifest=load(ROOT/'metadata/manifest.json')
    audits=load(ROOT/'reports/dxf_audit.json')
    if any(a['status']!='readable' for a in audits):
        raise RuntimeError('Unreadable source DXF; inspect dxf_audit.json')
    comparison=comparisons(audits,manifest)
    print('Legacy comparisons done',flush=True)
    dups=duplicates(audits,manifest)
    print(f'Duplicate analysis done: {len(dups["same_linework_groups"])} same-linework groups, {len(dups["near_duplicate_candidates"])} candidate pairs',flush=True)
    with cf.ProcessPoolExecutor(max_workers=4) as pool:
        pairs=[]
        for i,p in enumerate(pool.map(build_pair,manifest),1):
            pairs.append(p)
            if i%20==0 or p['status']!='ok':print(f'Pairs {i}/{len(manifest)}: {p["status"]}',flush=True)
    write_json(ROOT/'reports/pair_verification.json',pairs)
    summary=make_report(manifest,audits,pairs,comparison,dups)
