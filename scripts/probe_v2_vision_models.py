"""Small synthetic image + JSON capability/permission probe; not a CAD benchmark."""
import base64
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
import time

from PIL import Image, ImageDraw, ImageFont
import openai

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.config.config import Settings
from src.vlm.gateway import _parse_json_response


def main():
    cfg = Settings('src/config/settings_v2.yaml')
    directory = ROOT / 'output/v2/vision_probe'
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / 'fixture.png'
    image = Image.new('RGB', (400, 160), 'white')
    draw = ImageDraw.Draw(image)
    font = ImageFont.truetype('C:/Windows/Fonts/arial.ttf', 52)
    draw.text((15, 45), '7384', font=font, fill='black')
    draw.polygon([(290, 20), (365, 140), (215, 140)], fill=(20, 160, 80))
    image.save(path)
    image_url = 'data:image/png;base64,' + base64.b64encode(path.read_bytes()).decode('ascii')
    prompt = ('Inspect the attached test image. Return JSON only with "code" '
              '(the four digits shown), "shape" (the name of the single geometric shape), '
              'and "color" (the shape color).')
    client = openai.Client(api_key=cfg.llm_api_key, base_url=cfg.llm_base_url,
                           timeout=60, max_retries=0)
    report = {'checked_at_utc': datetime.now(timezone.utc).isoformat(),
              'endpoint': cfg.llm_base_url, 'scope': 'Synthetic image access and JSON probe only',
              'fixture_sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
              'expected': {'code': '7384', 'shape': 'triangle', 'color': 'green'}, 'models': []}
    for model in ('Qwen3.7-Plus', 'GLM-4.6V', 'DeepSeek-V4-Flash-Vision-Exp'):
        row = {'model': model}
        start = time.monotonic()
        try:
            extra = {'enable_thinking': False} if model.startswith('Qwen') else {'thinking': {'type': 'disabled'}}
            result = client.chat.completions.create(
                model=model, temperature=0, max_tokens=256,
                response_format={'type': 'json_object'}, extra_body=extra,
                messages=[{'role': 'user', 'content': [
                    {'type': 'text', 'text': prompt},
                    {'type': 'image_url', 'image_url': {'url': image_url, 'detail': 'high'}}]}])
            choice = result.choices[0]
            payload = _parse_json_response(choice.message.content or '')
            passed = str(payload.get('code')) == '7384' and str(payload.get('shape', '')).lower() == 'triangle' and str(payload.get('color', '')).lower() == 'green'
            row.update(request_accepted=True, returned_model=result.model,
                       parsed_json=payload, finish_reason=choice.finish_reason,
                       fixture_passed=passed)
        except Exception as exc:
            row.update(request_accepted=False, fixture_passed=False,
                       error_type=type(exc).__name__, status_code=getattr(exc, 'status_code', None))
            body = getattr(exc, 'body', None)
            error = body.get('error', body) if isinstance(body, dict) else {}
            if isinstance(error, dict):
                message = str(error.get('message', ''))
                row['provider_message'] = message.replace(cfg.llm_api_key, '[redacted]')[:500] if cfg.llm_api_key else message[:500]
        row['seconds'] = round(time.monotonic() - start, 2)
        report['models'].append(row)
        (directory / 'results.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
        print(json.dumps(row, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
