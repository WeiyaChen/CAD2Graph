"""Render repair + exactly 54 authorized retries; score all 140 including failures."""
import argparse
import base64
import concurrent.futures
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.vlm.render_repair import repair_svg, RENDER_VERSION
from src.vlm.media import CoordinateFrame, prepare_images, frame_for_path
from src.vlm.direct import PROMPT_V2, SYSTEM_PROMPT
from src.vlm.gateway import _parse_json_response
from src.vlm.schema import payload_to_jsonld, CONTEXT

VERSION = os.environ.get('CAD2GRAPH_DATASET_VERSION', 'v2').strip().lower()
if VERSION not in {'v2', 'v3'}:
    raise RuntimeError('Unsupported dataset version: '+VERSION)
ORIGINAL = ROOT/f'output/{VERSION}/bench/direct_vlm/direct_Qwen3.7-Plus'
WORK = ROOT/f'output/{VERSION}/direct_vlm_supplement'
BENCH = ROOT/f'output/{VERSION}/bench/direct_vlm_repaired'
FINAL = BENCH/'direct_Qwen3.7-Plus'
EMPTY = {'@context':CONTEXT,'@graph':[]}


def save(path, value):
    temp = path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf-8')
    temp.replace(path)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--prepare-only',action='store_true')
    args=ap.parse_args()
    for directory in [WORK,WORK/'renders',WORK/'attempts',FINAL]:
        directory.mkdir(parents=True,exist_ok=True)
    original_bytes=(ORIGINAL/'manifest.json').read_bytes()
    manifest=json.loads(original_bytes)
    success_statuses={'ok','skipped'}
    for row in manifest['items']:
        if row['status'] in success_statuses:
            name=Path(row['input']).stem
            checkpoint=json.loads((ORIGINAL/'checkpoints'/(name+'.json')).read_text(encoding='utf-8'))
            assert checkpoint['output_sha256']==hashlib.sha256((ORIGINAL/(name+'.jsonld')).read_bytes()).hexdigest(), name
            assert checkpoint['input_sha256']==hashlib.sha256((ROOT/row['input']).read_bytes()).hexdigest(), name
    save(WORK/'original_manifest.json',manifest)
    if VERSION=='v2':
        targets=[r for r in manifest['items'] if r.get('error') in {
            'ValueError: VLM returned no valid spaces','APIConnectionError: Connection error.'}]
        assert len(targets)==54 and len(manifest['items'])==140
        preserved_failures=[r for r in manifest['items']
                            if r['status'] not in success_statuses and r not in targets]
    else:
        targets=[r for r in manifest['items'] if r['status'] not in success_statuses]
        preserved_failures=[]
        assert len(manifest['items'])==140
    preserved_successes=sum(r['status'] in success_statuses for r in manifest['items'])
    plan={'dataset':VERSION,'model':'Qwen3.7-Plus','total_drawings':len(manifest['items']),
          'retry_count':len(targets),'preserved_successes':preserved_successes,
          'preserved_structured_output_failures':len(preserved_failures),
          'render_version':RENDER_VERSION,'source_manifest_sha256':hashlib.sha256(original_bytes).hexdigest(),
          'protocol':('Repair original no-space inputs; retry transport/processing failures unchanged; '
                      'preserve only failures excluded by the versioned protocol; all final failures '
                      'score as empty predictions.'),
          'prompt_sha256':hashlib.sha256((SYSTEM_PROMPT+'\n'+PROMPT_V2).encode()).hexdigest()}
    save(WORK/'plan.json',plan)
    state=dict(plan,status='preparing',updated_at_utc=datetime.now(timezone.utc).isoformat())
    save(WORK/'status.json',state)
    prepared=[]
    for index,row in enumerate(targets,1):
        source=ROOT/row['input']; stem=source.stem
        image=WORK/'renders'/(stem+'.png'); meta_path=image.with_suffix('.json')
        source_hash=hashlib.sha256(source.read_bytes()).hexdigest()
        meta=json.loads(meta_path.read_text(encoding='utf-8')) if meta_path.exists() else {}
        if meta.get('render_version')=='dominant-component-v3':
            fraction=meta.get('dominant_component_fraction',0)
            ratio=meta.get('component_size_ratio',0)
            new_decision=fraction>=.60 or (fraction>=.25 and ratio>=1.2)
            if (meta.get('unchanged_transport_retry') or
                    meta.get('used_dominant_component')==new_decision):
                # v4 changes only selection; keep identical viewports when the
                # selection decision is unchanged.
                meta['render_version']=RENDER_VERSION
                meta['equivalent_viewport_migrated_from']='dominant-component-v3'
                save(meta_path,meta)
        reusable=(image.exists() and meta.get('source_sha256')==source_hash
                  and meta.get('render_version')==RENDER_VERSION
                  and meta.get('image_sha256')==hashlib.sha256(image.read_bytes()).hexdigest())
        if not reusable:
            if 'no valid spaces' in row['error']:
                _,frame,meta=repair_svg(source,image,meta_path)
            else:
                image.write_bytes(base64.b64decode(prepare_images(source)[0].split(',',1)[1]))
                frame=frame_for_path(source)
                meta={'render_version':RENDER_VERSION,'source_sha256':source_hash,
                      'image_sha256':hashlib.sha256(image.read_bytes()).hexdigest(),
                      'unchanged_transport_retry':True}
            meta['frame']=asdict(frame)
            save(meta_path,meta)
        prepared.append(dict(row,stem=stem,image=str(image),metadata=meta))
        print('Prepared %d/%d %s'%(index,len(targets),stem),flush=True)
    # Contact sheets for inspection of every repaired viewport; no GT supplied.
    from PIL import Image,ImageDraw
    for page in range((len(prepared)+17)//18):
        sheet=Image.new('RGB',(1200,6*250),'white')
        for i,row in enumerate(prepared[page*18:(page+1)*18]):
            image=Image.open(row['image']).convert('RGB');image.thumbnail((390,220))
            x=(i%3)*400;y=(i//3)*250
            sheet.paste(image,(x+(400-image.width)//2,y+25))
            ImageDraw.Draw(sheet).text((x+5,y+5),row['stem'],fill='black')
        sheet.save(WORK/('contact_sheet_%d.png'%(page+1)))
    if args.prepare_only:
        state.update(status='prepared');save(WORK/'status.json',state);return 0
    import openai
    from src.config.config import Settings
    cfg=Settings(f'src/config/settings_{VERSION}.yaml')
    client=openai.Client(api_key=cfg.llm_api_key,base_url=cfg.llm_base_url,timeout=300,max_retries=1)
    state.update(status='running');save(WORK/'status.json',state)

    def run(row):
        checkpoint=WORK/'attempts'/(row['stem']+'.json')
        signature={'image_sha256':row['metadata']['image_sha256'],'prompt_sha256':plan['prompt_sha256'],
                   'model':plan['model'],'render_version':RENDER_VERSION}
        if checkpoint.exists():
            previous=json.loads(checkpoint.read_text(encoding='utf-8'))
            output=FINAL/(row['stem']+'.jsonld')
            if (previous.get('status')!='request_or_processing_failure'
                    and all(previous.get(k)==v for k,v in signature.items()) and output.exists()
                    and previous.get('output_sha256')==hashlib.sha256(output.read_bytes()).hexdigest()):
                return previous
        event=dict(signature,input=row['input'],stem=row['stem'],original_error=row['error'])
        start=time.monotonic()
        prediction=EMPTY
        try:
            url='data:image/png;base64,'+base64.b64encode(Path(row['image']).read_bytes()).decode('ascii')
            response=client.chat.completions.create(model=plan['model'],temperature=0,max_tokens=16384,
                response_format={'type':'json_object'},extra_body={'enable_thinking':False},messages=[
                    {'role':'system','content':SYSTEM_PROMPT},
                    {'role':'user','content':[{'type':'text','text':PROMPT_V2},
                        {'type':'image_url','image_url':{'url':url,'detail':'high'}}]}])
            (WORK/'attempts'/(row['stem']+'.response.json')).write_text(response.model_dump_json(indent=2),encoding='utf-8')
            choice=response.choices[0];payload=_parse_json_response(choice.message.content)
            event.update(finish_reason=choice.finish_reason,usage=response.usage.model_dump() if response.usage else None)
            if choice.finish_reason!='stop' or not isinstance(payload.get('spaces'),list):
                event.update(status='structured_output_failure')
            else:
                prediction=payload_to_jsonld(payload,CoordinateFrame(**row['metadata']['frame']))
                event.update(status='ok' if prediction['@graph'] else 'no_valid_spaces',spaces=len(prediction['@graph']))
        except Exception as exc:
            event.update(status='request_or_processing_failure',error=('%s: %s'%(type(exc).__name__,exc)).replace(cfg.llm_api_key,'[redacted]'))
        output=FINAL/(row['stem']+'.jsonld');save(output,prediction)
        event.update(seconds=round(time.monotonic()-start,3),output_sha256=hashlib.sha256(output.read_bytes()).hexdigest())
        save(checkpoint,event)
        return event

    events=[]
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        futures=[pool.submit(run,row) for row in prepared]
        for future in concurrent.futures.as_completed(futures):
            event=future.result();events.append(event)
            state.update(finished_retries=len(events),successful_retries=sum(r['status']=='ok' for r in events),
                         failed_retries=sum(r['status']!='ok' for r in events),last_item=event,
                         updated_at_utc=datetime.now(timezone.utc).isoformat())
            save(WORK/'status.json',state)
            print('[%d/54] %s %s'%(len(events),event['status'],event['stem']),flush=True)
    if any(r['status']=='request_or_processing_failure' for r in events):
        state.update(status='needs_request_failure_review_or_retry')
        save(WORK/'status.json',state)
        return 1
    final_rows=[]
    by_stem={r['stem']:r for r in events}
    for row in manifest['items']:
        stem=Path(row['input']).stem;output=FINAL/(stem+'.jsonld')
        if row['status'] in success_statuses:
            shutil.copy2(ORIGINAL/output.name,output)
            final_rows.append(dict(row,status='preserved_original_success',output=str(output)))
        elif stem in by_stem:
            final_rows.append(by_stem[stem])
        else:
            save(output,EMPTY)
            final_rows.append(dict(row,status='preserved_structured_output_failure',
                                  scoring='empty prediction, retained in denominator',output=str(output)))
    assert len(list(FINAL.glob('*.jsonld')))==140
    save(FINAL/'manifest.json',dict(plan,items=final_rows,
        success_count=preserved_successes+sum(r['status']=='ok' for r in events),
        failure_count=len(preserved_failures)+sum(r['status']!='ok' for r in events)))
    state.update(status='evaluating');save(WORK/'status.json',state)
    result=subprocess.call([sys.executable,'-u','scripts/evaluate_benchmark.py','--bench-dir',str(BENCH),
        '--gt-dir',f'output/{VERSION}/gt','--label-space-from',f'data/{VERSION}/cad2graph_sagee_gtc.labels.json',
        '--folds-dir',f'data/{VERSION}/holdout_gtc','--out-json',str(BENCH/'scores.json'),
        '--exclude'],cwd=ROOT)
    state.update(status='completed' if result==0 else 'evaluation_failed',evaluation_returncode=result,
                 updated_at_utc=datetime.now(timezone.utc).isoformat())
    save(WORK/'status.json',state)
    return result


if __name__=='__main__':
    raise SystemExit(main())
