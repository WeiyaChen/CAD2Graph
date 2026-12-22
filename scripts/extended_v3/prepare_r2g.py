"""Package official inference sources and preserve its demo loop verbatim except IO and a watchdog."""
from pathlib import Path
import hashlib, zipfile, textwrap
base=Path('output/v3/bench/extended_20261219')
src=base/'assets/R2G'
demo=(src/'demo.py').read_text(encoding='utf8')
loop=textwrap.dedent(demo[demo.index('            # data from cpu to cuda'):demo.index('            # visualize')])
assert 'range(9999999)' in loop
loop=loop.replace('range(9999999)','range(512)')
header=demo[:demo.index('torch.set_printoptions')].replace('from engine import train_one_epoch, evaluate_iter','')
run=header+"""
from util.semantics_dict import semantics_dict_rev
from util.metric_utils import get_results_float_with_semantic
import traceback,hashlib
assert torch.cuda.is_available()
print(torch.__version__,torch.cuda.get_device_name(0))
args=get_args_parser().parse_args([])
args.resume="checkpoint0299.pth"
assert hashlib.file_digest(open(args.resume,"rb"), "sha256").hexdigest()=="4fd7a69990da0aaa614ffd7a3c07537f0d4a3f072cd94684e857e23ebb7ccecb"
set_random_seed(args)
model=build_model(args)
with torch.serialization.safe_globals([argparse.Namespace]):
    ck=torch.load(args.resume,map_location='cpu',weights_only=True)
print(model.load_state_dict(ck["model"],strict=True))
del ck
model.eval()
assert next(model.parameters()).is_cuda
postprocessor=build_postprocessor()
dataset=MyDataset_demo("input")
dataset.img_files=sorted(p for p in dataset.img_files if p.endswith('.png'))
assert len(dataset)==140
dest=Path('r2g_raw')
dest.mkdir(exist_ok=True)
@torch.no_grad()
def infer(data):
"""+textwrap.indent(loop,'    ')+"""
    points,edges=get_results_float_with_semantic(best_result)
    return dict(wall_edges=[[[float(x) for x in pt[:2]] for pt in e] for e in edges],
        iterations=iter_time+1,rooms=[dict(label=semantics_dict_rev[int(label)],polygon=[[float(x),float(y)] for x,y,*_ in cycle]) for cycle,label in zip(simple_cycles,results)])
for i,filename in enumerate(dataset.img_files):
    set_random_seed(args)
    output=dest/Path(filename).with_suffix('.json').name
    if output.exists(): continue
    start=time.time()
    try:
        row=infer(utils.collate_fn([dataset[i]]))
    except (IndexError,KeyError,ValueError,ZeroDivisionError) as e:
        if i==0: raise
        traceback.print_exc()
        row=dict(error=repr(e),rooms=[])
    row.update(image=filename,seconds=time.time()-start,gpu=torch.cuda.get_device_name(0),peak_bytes=torch.cuda.max_memory_allocated())
    output.with_suffix('.tmp').write_text(json.dumps(row))
    output.with_suffix('.tmp').replace(output)
    print(filename,len(row['rooms']),row.get('error',''),round(row['seconds'],2),flush=True)
    if os.environ.get('SMOKE') and i>=2: break
"""
compile(run,'run_r2g.py','exec')
with zipfile.ZipFile(base/'R2G_gpu.zip','w',compression=zipfile.ZIP_DEFLATED) as z:
    for sub in ['models','datasets','util','args.py','LICENSE']:
        p=src/sub
        for f in sorted(p.rglob('*.py')) if p.is_dir() else [p]:
            data=f.read_text(encoding='utf8')
            if f.name=='backbone.py': data=data.replace('pretrained=True','weights=None')
            if f.name=='dataset_demo.py': data=data.replace('Image.ANTIALIAS','Image.Resampling.LANCZOS')
            z.writestr(f.relative_to(src).as_posix(),data)
    z.writestr('run_r2g.py',run)
print(hashlib.sha256(run.encode()).hexdigest())
