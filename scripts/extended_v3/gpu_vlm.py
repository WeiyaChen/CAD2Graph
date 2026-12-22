"""GPU inference with the mudasir13cs GRPO adapter. Run from the staged directory."""
import gc,hashlib,json,os,time
from pathlib import Path
import torch,peft,transformers
from PIL import Image
from transformers import AutoProcessor,Qwen2_5_VLForConditionalGeneration
from peft import PeftModel
assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
torch.manual_seed(42)
def digest(path):
    with open(path,'rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()
integrity={'base/model-00001-of-00002.safetensors':'41a8895c164b4d32bae6b302f4603fcbc1797f32dafa45c7e9bcda23c6755df8',
'base/model-00002-of-00002.safetensors':'365531ff8752420e89dee707b79d021fb2d6e25abafe486f080555a4fe6972e4',
'adapter/adapter_model.safetensors':'089892a8815310bce15d6bf6d1fb082926f46a135b9550c6381ac192901d0132'}
for name,value in integrity.items(): assert digest(name)==value,name
prompt=('You are a floor plan vectorization expert. Extract wall, door, window geometry '
        'from floor plan images into structured JSON.\n\nOutput ONLY valid JSON with this schema:\n'
        '{"walls":[{"id":"wall_N","start":[x,y],"end":[x,y],"thickness":T,"curvature":0,'
        '"openings":[{"type":"door"|"window","center":D,"width":W}]}],'
        '"rooms":[{"label":"room_type","walls":["wall_N",...]}]}\n'
        'Coordinates normalized so longer image edge = 1024.')
request='Vectorize this floor plan into structured JSON with all walls, doors, windows, and rooms.'
settings=json.loads(Path('adapter_processor.json').read_text())['image_processor']['size']
proc=AutoProcessor.from_pretrained('./base',local_files_only=True,min_pixels=settings['shortest_edge'],max_pixels=settings['longest_edge'])
proc.image_processor.size=settings.copy()
assert proc.image_processor.size==settings,proc.image_processor.size
proc.tokenizer.padding_side='left'
text=proc.apply_chat_template([dict(role='system',content=[dict(type='text',text=prompt)]),
 dict(role='user',content=[dict(type='image'),dict(type='text',text=request)])],tokenize=False,add_generation_prompt=True)
model=Qwen2_5_VLForConditionalGeneration.from_pretrained('./base',local_files_only=True,
 dtype=torch.bfloat16,attn_implementation='sdpa',device_map={'':'cuda:0'})
model=PeftModel.from_pretrained(model,'./adapter',local_files_only=True,is_trainable=False)
assert any('lora_B' in n and t.detach().abs().max().item()>0 for n,t in model.named_parameters())
model=model.merge_and_unload(safe_merge=True).eval()
assert all(t.is_cuda for t in model.parameters())
gc.collect()
torch.cuda.empty_cache()
out=Path('vlm_raw')
out.mkdir(exist_ok=True)
run=dict(gpu=torch.cuda.get_device_name(0),versions=[torch.__version__,transformers.__version__,peft.__version__],
  prompt=text,sha256=integrity,visual_tokens=[256,1280],processor_sha256=digest('adapter_processor.json'),max_new_tokens=4096,do_sample=False,seed=42,dtype="bfloat16",adapter="merged for inference",source=digest(__file__))
Path('vlm_manifest.json').write_text(json.dumps(run,indent=2))
print(run,flush=True)
def location(p): return out/p.with_suffix('.json').name
@torch.inference_mode()
def generate(files):
    start=time.time()
    torch.cuda.reset_peak_memory_stats()
    batch=proc(text=[text]*len(files),images=[Image.open(p).convert('RGB') for p in files],
               return_tensors='pt',padding=True).to('cuda:0')
    print('started',[p.stem for p in files],batch.input_ids.shape,flush=True)
    assert all(256-32 <= int(g.prod())//4 <= 1280+32 for g in batch.image_grid_thw)
    tokens=model.generate(**batch,max_new_tokens=4096,do_sample=False,use_cache=True)
    ans=tokens[:,batch.input_ids.shape[1]:].cpu()
    decoded=proc.batch_decode(ans,skip_special_tokens=True,clean_up_tokenization_spaces=False)
    seconds=time.time()-start
    for p,ids,raw,grid in zip(files,ans,decoded,batch.image_grid_thw.tolist()):
        count=int((ids!=proc.tokenizer.pad_token_id).sum())
        row=dict(image=p.name,image_hash=digest(p),grid=grid,raw=raw,tokens=count,batch=len(files),batch_time=seconds,
                 peak_bytes=torch.cuda.max_memory_allocated(),gpu=run['gpu'])
        dest=location(p)
        dest.with_suffix('.tmp').write_text(json.dumps(row,ensure_ascii=False))
        dest.with_suffix('.tmp').replace(dest)
        print(p.name,count,len(raw),round(seconds,2),row['peak_bytes'],flush=True)
def process(files):
    try:
        generate(files)
        return
    except torch.cuda.OutOfMemoryError:
        if len(files)==1: raise
        print('Reducing batch after CUDA OOM',len(files),flush=True)
    gc.collect()
    torch.cuda.empty_cache()
    mid=len(files)//2
    process(files[:mid])
    process(files[mid:])
files=sorted(Path('input').glob('*.png'))
assert len(files)==140
if os.environ.get('SMOKE'): files=files[:3]
files=[p for p in files if not location(p).exists()]
bs=int(os.environ.get("BS",6))
for a in range(0,len(files),bs): process(files[a:a+bs])
print('done',len(list(out.glob("*.json"))),flush=True)
