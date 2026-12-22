"""Verify source immutability, output cardinalities and manifest integrity."""
from pathlib import Path
import sys as _layout_sys
_layout_sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from scripts.dataset.layout import DATA_ROOT, PROJECT_ROOT, WORKSPACE_ROOT, resolve_source
import hashlib,json

ROOT = DATA_ROOT / "cad_dataset_v2"
BASE = WORKSPACE_ROOT
def load(rel):return json.loads((ROOT/rel).read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

if __name__=='__main__':
    manifest=load('metadata/manifest.json')
    snapshots=load('metadata/source_snapshots.json')
    pairs=load('reports/pair_verification.json')
    errors=[]
    for item in snapshots:
        if sha(resolve_source(item['source']))!=item['sha256']:errors.append('source_changed:'+item['source'])
        if sha(ROOT/item['snapshot'])!=item['sha256']:errors.append('snapshot_changed:'+item['snapshot'])
    for r in manifest:
        for kind in ['raw','annotated']:
            if sha(ROOT/r[kind+'_path'])!=r[kind+'_sha256']:
                errors.append('output_hash_mismatch:'+r['drawing_id']+':'+kind)
        if r.get('split'):errors.append('unexpected_split:'+r['drawing_id'])
    for sub in ['raw','annotated','converted']:
        count=len(list((ROOT/sub).glob('*.dxf')))
        if count!=140:errors.append(f'{sub}_count:{count}')
    if len(manifest)!=140 or len({r['drawing_id'] for r in manifest})!=140:errors.append('manifest_cardinality')
    if len(snapshots)!=300:errors.append('snapshot_cardinality')
    if len(pairs)!=140 or any(p['status']!='ok' or p['saved_raw_gt_entities'] or p['saved_raw_audit_errors'] or p['saved_annotated_audit_errors'] for p in pairs):
        errors.append('pair_verification_failed')
    result={'status':'passed' if not errors else 'failed','source_files_verified_unchanged':len(snapshots),
        'source_snapshots_verified':len(snapshots),'output_hashes_verified':2*len(manifest),
        'unique_drawing_ids':len({r['drawing_id'] for r in manifest}),
        'raw_pairs_verified_free_of_gt_layer_entities':sum(p['saved_raw_gt_entities']==0 for p in pairs),
        'split_created':False,'errors':errors,
        'scope':'Technical delivery verification only; annotation quality and external geometry remain as documented review items.'}
    (ROOT/'reports/delivery_verification.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(result,ensure_ascii=True),flush=True)
    if errors:raise SystemExit(1)
