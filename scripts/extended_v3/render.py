"""Create image-only inference inputs with deterministic IDs. No GT files."""
import json,hashlib,os
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from PIL import Image
from src.vlm.render_repair import repair_svg
from src.experiment.bench_metrics import drawing_key
from zipfile import ZipFile
base=Path("output/v3/bench/extended_20261219")
def render(job):
    i,src=job
    dest=base/"input"/f"{i:03}.png"
    meta=base/"frames"/f"{i:03}.json"
    if not (meta.exists() and dest.exists()):
        repair_svg(src,dest,meta)
    row=json.loads(meta.read_text('utf8'))
    assert row['source_sha256']==hashlib.sha256(src.read_bytes()).hexdigest()
    assert row['image_sha256']==hashlib.sha256(dest.read_bytes()).hexdigest()
    row.update(size=Image.open(dest).size,name=src.stem,key=drawing_key(str(src)),image=dest.name)
    print(i,src.name,row['size'],flush=True)
    return row
if __name__=="__main__":
    keys=sorted(json.loads((base.parent/'common/manifest.json').read_text('utf8'))['benchmark_keys'])
    files={drawing_key(str(p)):p for p in Path('input_data/v3/svg').glob('*.svg')}
    assert len(keys)==len(set(keys))==140
    for d in ('frames','input'): (base/d).mkdir(exist_ok=True,parents=True)
    with ProcessPoolExecutor(6) as pool:
        rows=list(pool.map(render,enumerate(files[k] for k in keys)))
    (base/'images.json').write_text(json.dumps(rows,indent=2,ensure_ascii=False),'utf8')
    with ZipFile(base/'images.zip','w') as z:
        for r in rows: z.write(base/'input'/r['image'],'input/'+r['image'])
