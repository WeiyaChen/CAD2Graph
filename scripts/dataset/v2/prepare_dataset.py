"""Reproducible source snapshot and DWG conversion. Never writes to source folders."""
from pathlib import Path
import sys as _layout_sys
_layout_sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from scripts.dataset.layout import DATA_ROOT, PROJECT_ROOT, WORKSPACE_ROOT, resolve_source
import concurrent.futures as cf
import csv, hashlib, json, re, shutil, subprocess, sys

BASE = WORKSPACE_ROOT
ROOT = DATA_ROOT / 'cad_dataset_v2'
SOURCE = DATA_ROOT / 'sources' / '数据集 - 修改-140个' / '数据集 - 修改-140个'
EXE = PROJECT_ROOT / 'tools/dataset/libredwg-0.14-win64/dwg2dxf.exe'
# Map private source directory names to stable IDs outside the repository.
SOURCE_IDS = ROOT / 'source_ids.json'


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def write_json(p, data):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf-8')

def copy_verified(src, dst):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        if sha(src) != sha(dst):
            raise RuntimeError(f'Refusing to overwrite differing snapshot: {dst}')
    else:
        shutil.copy2(src, dst)
    if sha(src) != sha(dst):
        raise RuntimeError(f'Copy verification failed: {dst}')
    return {'source': str(src.relative_to(BASE)), 'snapshot': str(dst.relative_to(ROOT)),
            'sha256': sha(src), 'bytes': src.stat().st_size}

def prepare():
    people = json.loads(SOURCE_IDS.read_text(encoding='utf-8'))
    if not isinstance(people, dict) or not all(
        isinstance(v, str) and re.fullmatch(r'[a-z0-9_-]+', v) for v in people.values()
    ) or len(set(people.values())) != len(people):
        raise ValueError('Expected unique source IDs in source_ids.json')
    snapshots, records = [], []
    for p in sorted(SOURCE.rglob('*.dwg')):
        owner = p.parent.name
        if owner in people:
            m = re.search(r'1梯(\d+)-(\d+)$', p.stem)
            if not m:
                raise ValueError(str(p))
            family, index = map(int, m.groups())
            key = f'{people[owner]}_1t{family}_{index:03d}'
            kind = 'candidate_new'
        else:
            m = re.fullmatch(r'(\d+)suite_annotated \((\d+)\)', p.stem)
            if not m:
                raise ValueError(str(p))
            family, index = map(int, m.groups())
            key = f'{family}suite ({index})'
            kind = 'legacy_revision'
        dst = ROOT / 'sources/dwg' / f'{key}.dwg'
        snapshots.append(copy_verified(p, dst))
        records.append({'drawing_id': key, 'kind': kind, 'source_person': owner,
                        'source_name': p.name, 'source_path': str(p.relative_to(BASE)),
                        'source_sha256': sha(p), 'family_units_per_core_from_filename': family,
                        'source_index': index, 'dwg_snapshot': str(dst.relative_to(ROOT)),
                        'converted_dxf': f'converted/{key}_annotated.dxf',
                        'split': '', 'acceptance': 'pending'})
    for label, source_root in [('experiment_baseline', BASE / 'CAD2Graph/input_data'),
                               ('original_dataset', DATA_ROOT / 'cad_dataset')]:
        for sub, src_sub in [('raw', 'dxf' if label == 'experiment_baseline' else 'raw'),
                             ('annotated', 'dxf_gt' if label == 'experiment_baseline' else 'annotated')]:
            for p in sorted((source_root / src_sub).glob('*.dxf')):
                if p.stem.lower().startswith('sample'):
                    continue
                snapshots.append(copy_verified(p, ROOT / 'sources/legacy' / label / sub / p.name))
    write_json(ROOT / 'metadata/source_snapshots.json', snapshots)
    write_json(ROOT / 'metadata/manifest.json', records)
    print(f'Snapshots verified: {len(snapshots)}; drawings: {len(records)}', flush=True)
    return records

def convert(r):
    src = ROOT / r['dwg_snapshot']
    dst = ROOT / r['converted_dxf']
    dst.parent.mkdir(parents=True, exist_ok=True)
    log = ROOT / 'reports/conversion_logs' / f"{r['drawing_id']}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    cmd = [str(EXE), '-v0', '-o', str(dst), str(src)]
    if dst.exists() and log.exists():
        return {'drawing_id': r['drawing_id'], 'status': 'existing', 'output_bytes': dst.stat().st_size}
    try:
        out = subprocess.run(cmd, capture_output=True, timeout=180)
        log.write_bytes(out.stdout + b'\n' + out.stderr)
        return {'drawing_id': r['drawing_id'], 'status': 'ok' if out.returncode == 0 and dst.exists() else 'failed',
                'exit_code': out.returncode, 'output_bytes': dst.stat().st_size if dst.exists() else 0,
                'log': str(log.relative_to(ROOT))}
    except Exception as e:
        log.write_text(repr(e), encoding='utf-8')
        return {'drawing_id': r['drawing_id'], 'status': 'failed', 'error': repr(e)}

if __name__ == '__main__':
    records = prepare()
    with cf.ThreadPoolExecutor(max_workers=4) as pool:
        results = []
        for i, result in enumerate(pool.map(convert, records), 1):
            results.append(result)
            if i % 20 == 0 or result['status'] == 'failed':
                print(f'Conversion {i}/{len(records)}: {result["status"]}', flush=True)
    write_json(ROOT / 'reports/conversion.json', results)
    write_json(ROOT / 'metadata/converter.json', {'name':'LibreDWG', 'version':'0.14',
        'url':'https://github.com/LibreDWG/libredwg/releases/download/0.14/libredwg-0.14-win64.zip',
        'archive_sha256':sha(PROJECT_ROOT / 'tools/dataset/libredwg-0.14-win64.zip'),
        'executable_sha256':sha(EXE), 'arguments':['-v0','-o','OUTPUT','INPUT'],
        'python':sys.executable})
    print('Conversion complete', flush=True)
