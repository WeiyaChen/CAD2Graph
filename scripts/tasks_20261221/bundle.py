from fixed import *
import zipfile,hashlib,shutil,re
source=Path('scripts/tasks_20261221')
if not (OUT/'README.md').exists():shutil.copyfile(source/'README.md',OUT/'README.md')
for t in ('report.md','comparisons.md'):
    for url in re.findall(r'\]\(([^)]+)\)',(OUT/t).read_text('utf8')):
        if not url.startswith('https://'):assert (OUT/url).exists()
paths=[p for p in OUT.rglob('*') if p.is_file() and p.name!='manifest.json']+list(source.glob('*.py'))+[source/'README.md']
deps=[Path('scripts/evaluate_benchmark.py'),Path('src/experiment/bench_metrics.py'),Path('src/topology/bot_builder.py'),Path('src/spatial/sagee/labels.py'),Path('data/v3/cad2graph_sagee_gtc.labels.json'),B/'common/manifest.json',ROOT/'manifest.json']
for folder in ('accuracy_v3','accuracy_plus5','coverage_v3'):
    deps+=list(Path('scripts',folder).glob('*.py'))
out=B/'CAD2KG_tasks_20261221_internal.zip'
manifest=dict(results={p.as_posix():sha(p) for p in paths},dependencies={p.as_posix():sha(p) for p in deps},references={k:sha(GT[k]) for k in KEYS},groups=62,drawings=140,geometry='IoU > 0.7',downstream='IoU > 0.5',fallback=False)
assert not out.exists()
save(OUT/'manifest.json',manifest)
with zipfile.ZipFile(out,'x',compression=zipfile.ZIP_DEFLATED) as z:
    for f in paths+[OUT/'manifest.json']:z.write(f,f.as_posix())
with zipfile.ZipFile(out) as z:
    assert z.testzip() is None
    for name,h in manifest['results'].items():assert hashlib.sha256(z.read(name)).hexdigest()==h
    print(len(z.namelist()),sha(out))
