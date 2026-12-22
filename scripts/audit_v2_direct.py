"""Offline render audit; optional raw-response probes for failed Direct VLM items."""
import argparse
import base64
import io
import json
import sys
import time
from pathlib import Path
from collections import Counter
from PIL import Image, ImageDraw
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.vlm.media import prepare_images, frame_for_path
from src.vlm.direct import PROMPT_V2, SYSTEM_PROMPT
from src.vlm.gateway import _parse_json_response
from src.vlm.schema import payload_to_jsonld

OUT = ROOT / 'output/v2/direct_vlm_audit'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--probe', action='store_true')
    parser.add_argument('--only', nargs='*')
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    manifest = json.loads((ROOT / 'output/v2/bench/direct_vlm/direct_Qwen3.7-Plus/manifest.json').read_text(encoding='utf-8'))
    groups = {}
    for row in manifest['items']:
        group = row.get('error', 'ok')
        groups.setdefault(group, []).append(row)
    selected = []
    for group, rows in groups.items():
        selected.extend(rows[:2])
    selected.extend(r for r in manifest['items'] if Path(r['input']).stem == 'wang_1t6_003')
    selected = list({r['input']: r for r in selected}.values())
    if args.only:
        selected = [r for r in selected if Path(r['input']).stem in args.only]
    report = {'original_counts': {k: len(v) for k,v in groups.items()}, 'samples': []}
    thumbs = []
    if args.probe:
        import openai
        from src.config.config import Settings
        cfg = Settings('src/config/settings_v2.yaml')
        client = openai.Client(api_key=cfg.llm_api_key, base_url=cfg.llm_base_url, timeout=150, max_retries=0)
    for row in selected:
        source = ROOT / row['input']
        cached = OUT / (source.stem + '.png')
        if cached.exists():
            raw = cached.read_bytes()
            urls = ['data:image/png;base64,' + base64.b64encode(raw).decode('ascii')]
        else:
            urls = prepare_images(source)
            raw = base64.b64decode(urls[0].split(',',1)[1])
        image = Image.open(io.BytesIO(raw)).convert('RGB')
        image.save(OUT / (source.stem + '.png'))
        pixels = np.asarray(image)
        item = {'input': row['input'], 'original_error': row.get('error'),
                'size': list(image.size), 'near_black_fraction': float((pixels.max(axis=2)<20).mean()),
                'near_white_fraction': float((pixels.min(axis=2)>235).mean())}
        thumb = image.copy()
        thumb.thumbnail((420,350))
        tile = Image.new('RGB',(440,390),'#dddddd')
        tile.paste(thumb,((440-thumb.width)//2,30))
        ImageDraw.Draw(tile).text((5,5),source.stem[:55],fill='black')
        thumbs.append(tile)
        if args.probe and row['status'] == 'error':
            start = time.monotonic()
            try:
                response = client.chat.completions.create(model='Qwen3.7-Plus',temperature=0,max_tokens=16384,
                    response_format={'type':'json_object'},extra_body={'enable_thinking':False},messages=[
                        {'role':'system','content':SYSTEM_PROMPT},
                        {'role':'user','content':[{'type':'text','text':PROMPT_V2},
                            {'type':'image_url','image_url':{'url':urls[0],'detail':'high'}}]}])
                (OUT / (source.stem + '.response.json')).write_text(response.model_dump_json(indent=2),encoding='utf-8')
                choice = response.choices[0]
                payload = _parse_json_response(choice.message.content)
                spaces = payload.get('spaces')
                graph = payload_to_jsonld(payload,frame_for_path(source))
                item['probe'] = {'finish_reason':choice.finish_reason,'payload_keys':list(payload),
                    'space_count':len(spaces) if isinstance(spaces,list) else None,
                    'valid_spaces':len(graph['@graph']),
                    'usage':response.usage.model_dump() if response.usage else None}
            except Exception as exc:
                item['probe'] = {'error':str(exc).replace(cfg.llm_api_key,'[redacted]')}
            item['probe']['seconds'] = round(time.monotonic()-start,2)
        report['samples'].append(item)
        (OUT/('probe_report.json' if args.probe else 'report.json')).write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
        print(json.dumps(item,ensure_ascii=False),flush=True)
    sheet = Image.new('RGB',(440*3,390*((len(thumbs)+2)//3)),'white')
    for i,tile in enumerate(thumbs):
        sheet.paste(tile,((i%3)*440,(i//3)*390))
    sheet.save(OUT/('probe_contact_sheet.png' if args.probe else 'contact_sheet.png'))


if __name__ == '__main__':
    main()
