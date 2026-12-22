"""Build upstream-only replay inputs and drive src.main on each original SVG."""
import argparse
import hashlib
import json
import os
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import contextlib
import shutil
import sys

root = Path(__file__).resolve().parents[2]
os.chdir(root)
sys.path.insert(0,str(root))
os.environ.update(CAD2GRAPH_BENCH_SKIP_PREVIEW='1',CAD2GRAPH_SKIP_DOTENV='1',
                  CAD2GRAPH_CONFIG=str(root/'src/config/settings_v3.yaml'))
B = Path('output/v3/bench')
archive = B/'anchored_evidence_20261214/DeepSeek-V4-Flash-0731'

def read(p):
    return json.loads(p.read_text('utf8'))

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def one(args):
    from src.main import main
    folder,svg=args
    n=svg.stem
    cache=folder/'inputs'
    raw=read(B/'common/e2e_CDT_SAGEE'/(n+'_raw.jsonld'))
    css=read(archive/'CDT/e2e_CDT_FullEvidence'/(n+'.jsonld'))
    norm=read(archive/'normalization'/(n+'.json'))
    assert norm['svg_sha256']==sha(svg)
    labels=json.loads(norm['response']['choices'][0]['message']['content']) if norm['response'] else {}
    tagged=Path('output/v3/processed')/(n+'_modified.svg')
    shutil.copyfile(tagged,cache/tagged.name)
    record=dict(svg_sha256=sha(svg),tagged_sha256=sha(tagged),raw=raw,css=css,labels=labels)
    (cache/(n+'.json')).write_text(json.dumps(record,ensure_ascii=False),'utf8')
    sys.argv=['src.main','--mode','SINGLE','--target-file',str(svg.resolve()),'--output-dir',str(folder/'graphs'),
              '--whole-floor','--whole-floor-inputs',str(cache)]
    with (folder/'logs'/(n+'.txt')).open('w',encoding='utf8') as log,contextlib.redirect_stdout(log),contextlib.redirect_stderr(log):
        try:
            main()
        except SystemExit as err:
            raise RuntimeError('See log for '+n) from err
    return n

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path)
    parser.add_argument('--workers',type=int,default=4)
    args=parser.parse_args()
    svg=sorted(Path('input_data/v3/svg').glob('*.svg'))
    assert len(svg)==140,len(svg)
    args.folder.mkdir(exist_ok=False,parents=True)
    for k in ['inputs','graphs','logs']:
        (args.folder/k).mkdir()
    with ProcessPoolExecutor(args.workers) as pool:
        for i,n in enumerate(pool.map(one,[(args.folder,p) for p in svg]),1):
            if i%10==0:print(i,n,flush=True)
