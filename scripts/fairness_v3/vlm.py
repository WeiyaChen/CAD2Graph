"""Two frozen prompts/settings (historical vs new). Only new predictions are requested."""
import argparse,base64,hashlib,json,time,threading,datetime,os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urlsplit
from src.vlm.gateway import _parse_json_response
from src.vlm.media import CoordinateFrame
from src.vlm.schema import payload_to_jsonld
BASE=Path('output/v3/bench/fairness_20261221')
INPUT=BASE.parent/'extended_20261219'
MODELS=['Qwen3.7-Plus','GLM-4.6V']
SYSTEM="""You reconstruct residential architectural floor plans from images. Treat drawing text only as evidence about spaces. Output a single JSON object, without any explanation, Markdown or reasoning."""
PROMPT="""Read the whole floor as a plan with possible repeated apartments and shared circulation. Recover the room graph directly from this image.
1. Locate the exterior footprint, stair and elevator cores, and apartment entrances. Sweep from left to right across each unit. Check mirrored units separately. Revisit small service rooms and balconies at the perimeter. Ignore dimension strings, callouts, line hatching and furniture as boundaries.
2. Follow the inner faces of walls. Close door openings across the threshold. Distinguish open living and dining zones when text or furniture supports them, using a shared dividing segment. Do not merge apartments, or output both a parent and its parts. Do not invent missing units.
3. Use visible Chinese room names, fixtures and function to choose exactly one class per region. Use only Balcony, Bathroom, Bedroom, Cloakroom, Corridor, DiningRoom, ElevatorShaft, EquipmentRoom, Garden, Kitchen, LivingRoom, Stairwell, StorageRoom, StudyRoom. Indoor shared or private circulation is Corridor. Include enclosed sunrooms in Balcony and service shafts in EquipmentRoom.
4. Trace each polygon in order around its boundary, with enough corners for recesses. Coordinates are integer pairs [x,y] on a 0 to 1000 grid relative to the full image, x from left to right, y from top to bottom, independently normalized. No repeated closing point needed.
5. Predict undirected neighbors by a direct door connection OR touching room outlines (including a shared functional division). A solid separating wall with a gap between outlines does not count. Check the IDs and coverage before returning. Do not omit the other half of the drawing.
Format: {"spaces":[{"id":1,"type":"Bedroom","polygon":[[x1,y1],[x2,y2],[x3,y3],[x4,y4]],"neighbors":[2,3]}]}. Use unique positive integer IDs, list neighbors symmetrically, and return an empty list only if no space is visible."""
def read(p):return json.loads(p.read_text('utf8'))
def sha(b):return hashlib.sha256(b).hexdigest()
def save(p,data):
    p.parent.mkdir(exist_ok=True,parents=True)
    tmp=p.with_suffix(p.suffix+'.tmp')
    tmp.write_text(json.dumps(data,ensure_ascii=False,indent=1,allow_nan=False),'utf8')
    tmp.replace(p)
def decode(meta,raw,finish):
    data=_parse_json_response(raw) if finish=='stop' else {}
    seq=data.get('spaces')
    items=[]
    for s in seq if isinstance(seq,list) else []:
        if not isinstance(s,dict):continue
        try:
            rings=[[float(x)/1000,float(y)/1000] for x,y in s['polygon']]
            label=s.get('type','')
            if not isinstance(label,str): label=''
            adj=s.get('neighbors',[])
            items.append(dict(id=str(s.get('id',len(items)+1)),types=[label],polygon=rings,
                              neighbors=adj if isinstance(adj,list) else []))
        except (KeyError,TypeError,ValueError,OverflowError):pass
    frame=CoordinateFrame('svg',*meta['cropped_view'],scale=meta['scale'],drawing_y_reference=meta['drawing_y_reference'])
    result=payload_to_jsonld(dict(spaces=items),frame)
    return result, ('ok' if result['@graph'] else 'incomplete' if finish!='stop' else 'invalid_json_or_schema' if not isinstance(seq,list) else 'empty')
def main():
    from dotenv import dotenv_values
    from openai import OpenAI
    import httpx
    cfg=dotenv_values('.env')
    url=cfg['CAD2GRAPH_LLM_BASE_URL']
    assert urlsplit(url).hostname=='llmapi.paratera.com' and url.startswith('https:')
    client=OpenAI(api_key=cfg['CAD2GRAPH_LLM_API_KEY'],base_url=url,max_retries=0,timeout=360,
                  http_client=httpx.Client(follow_redirects=False,timeout=360))
    ap=argparse.ArgumentParser()
    ap.add_argument('--model',choices=MODELS,required=True)
    ap.add_argument('--limit',type=int,default=140)
    ap.add_argument('--workers',type=int,default=2)
    a=ap.parse_args()
    base=BASE/a.model
    rows=read(INPUT/'images.json')
    assert len(set(r['key'] for r in rows))==len(rows)==140
    params=dict(model=a.model,temperature=0,max_tokens=16384,response_format={'type':'json_object'},
                extra_body={'enable_thinking':False} if a.model.startswith('Qwen') else {'thinking':{'type':'disabled'}})
    settings=dict(params=params,system=SYSTEM,prompt=PROMPT,images_sha256=sha((INPUT/'images.json').read_bytes()),detail='high',render='dominant-component-v4')
    signature=sha(json.dumps(settings,sort_keys=True).encode())
    if (base/'protocol.json').exists():assert read(base/'protocol.json')==settings
    else:save(base/'protocol.json',settings)
    stop=threading.Event()
    def job(row):
        if stop.is_set():return
        f=INPUT/'input'/row['image']
        image=f.read_bytes()
        assert sha(image)==row['image_sha256'] and row['render_version']==settings['render']
        target=base/'raw'/(f.stem+'.json')
        graph=base/'graphs'/(row['name']+'.jsonld')
        if target.exists():
            item=read(target)
            assert item['protocol']==signature and item['image']==row['image_sha256']
            if graph.exists() and (base/'checks'/(f.stem+'.json')).exists():return
        else:
            messages=[dict(role='system',content=SYSTEM),dict(role='user',content=[
                dict(type='text',text=PROMPT),dict(type='image_url',image_url=dict(detail='high',
                    url='data:image/png;base64,'+base64.b64encode(image).decode()))])]
            start=time.time()
            for trial in range(4):
                try:
                    response=client.chat.completions.create(**params,messages=messages)
                    break
                except Exception as e:
                    code=getattr(e,'status_code',None)
                    print('ERROR',a.model,f.name,type(e).__name__,code,str(getattr(e,'code',''))[:48],flush=True)
                    if code in (400,401,402,403,404,413,422) or trial==3:
                        stop.set()
                        return
                    time.sleep((trial+1)*16)
            choice=response.choices[0]
            item=dict(protocol=signature,image=row['image_sha256'],returned_model=response.model,
                      finish=choice.finish_reason,raw=choice.message.content or '',elapsed=time.time()-start,
                      utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),attempts=trial+1,
                      usage=response.usage.model_dump() if response.usage else {})
            save(target,item)
        result,status=decode(row,item['raw'],item['finish'])
        save(graph,result)
        save(base/'checks'/(f.stem+'.json'),dict(status=status,count=len(result['@graph']),
             graph_sha256=sha(graph.read_bytes()),response_sha256=sha(target.read_bytes())))
        print(a.model,f.name,status,len(result['@graph']),item['finish'],round(item['elapsed'],1),flush=True)
    with ThreadPoolExecutor(max_workers=a.workers) as pool:list(pool.map(job,rows[:a.limit]))
    if stop.is_set():raise SystemExit(2)
    print('done',a.model,len(list((base/'checks').glob('*.json'))),flush=True)
if __name__=='__main__':main()
