"""Bundle internal evidence with hashes, without images, original DXFs, GT or credentials."""
from extra import *
import shutil,zipfile,hashlib
if __name__=='__main__':
    scripts=Path('scripts/accuracy_plus5')
    if not (ROOT/'README.md').exists():shutil.copyfile(scripts/'README.md',ROOT/'README.md')
    files=[p for p in ROOT.rglob('*') if p.is_file() and p.suffix in ('.json','.jsonld','.gz','.md','.csv') and p.name!='manifest.json']
    files+=list(scripts.glob('*.py'))+[scripts/'README.md']
    files+=list(Path('scripts/accuracy_v3').glob('*.py'))+[Path('scripts/accuracy_v3/README.md')]
    extra=[Path(p) for p in ['src/experiment/bench_metrics.py','src/spatial/sagee/labels.py','scripts/evaluate_benchmark.py','src/topology/bot_builder.py',
          'scripts/coverage_v3/prepare.py','scripts/coverage_v3/verify.py','scripts/coverage_v3/trial.py','scripts/coverage_v3/native.py','src/io/svg_loader.py',
          'src/io/svg_parser.py','src/config/settings_v3.yaml','src/spatial/classifiers/normalizers.py','data/v3/cad2graph_sagee_gtc.labels.json']]
    record=dict(rounds=[4,5,6,7,8],limit=5,stop_rule='Complete five additional rounds, no further predictions',primary='v3',
                hashes={p.as_posix():sha(p) for p in files},project_dependencies={p.as_posix():sha(p) for p in extra})
    save(ROOT/'manifest.json',record)
    archive=B/'CAD2KG_accuracy_plus5_20261221_internal.zip'
    with zipfile.ZipFile(archive,'x',compression=zipfile.ZIP_DEFLATED) as z:
        for f in files+[ROOT/'manifest.json']:z.write(f,f.as_posix())
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None
        assert len(z.namelist())==len(record['hashes'])+1
        for k,h in record['hashes'].items():assert hashlib.sha256(z.read(k)).hexdigest()==h
        print(len(z.namelist()),archive.stat().st_size,sha(archive))
