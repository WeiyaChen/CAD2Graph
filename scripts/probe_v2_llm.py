"""Probe explicitly requested models on the currently configured endpoint.

Never prints credentials; each probe is a tiny completion, not a benchmark score.
"""
import json
import argparse
import os
from pathlib import Path
import sys
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
VERSION = os.environ.get('CAD2GRAPH_DATASET_VERSION', 'v2').strip().lower()
if VERSION not in {'v2', 'v3'}:
    raise RuntimeError('Unsupported dataset version: ' + VERSION)
os.environ['CAD2GRAPH_CONFIG'] = f'src/config/settings_{VERSION}.yaml'
from src.config.config import Settings


def main():
    import openai
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--model', action='append', choices=['GLM-5.3', 'DeepSeek-V4-Flash', 'DeepSeek-V4.1-Flash', 'DeepSeek-V4-Flash-0731'])
    args = ap.parse_args()
    cfg = Settings()
    client = openai.Client(api_key=cfg.llm_api_key, base_url=cfg.llm_base_url,
                           timeout=45, max_retries=0)
    path = ROOT / 'output' / VERSION / 'llm_availability.json'
    previous = json.loads(path.read_text(encoding='utf-8')).get('models', []) if path.exists() else []
    rows = {r['model']: r for r in previous}
    for model in (args.model or ['GLM-5.3', 'DeepSeek-V4-Flash-0731']):
        row = {'model': model, 'endpoint': cfg.llm_base_url}
        try:
            response = client.chat.completions.create(
                model=model, messages=[{'role': 'user', 'content': 'Reply only OK.'}],
                max_tokens=16, extra_body={'thinking': {'type': 'disabled'}})
            choice = response.choices[0]
            row.update(available=True, returned_model=response.model,
                       finish_reason=choice.finish_reason,
                       response_present=bool(choice.message.content))
        except Exception as exc:
            row.update(available=False, error_type=type(exc).__name__,
                       status_code=getattr(exc, 'status_code', None))
            body = getattr(exc, 'body', None)
            if isinstance(body, dict):
                error = body.get('error', body)
                if isinstance(error, dict):
                    row['provider_error_code'] = error.get('code')
                    message = str(error.get('message', ''))
                    if cfg.llm_api_key:
                        message = message.replace(cfg.llm_api_key, '[redacted]')
                    row['provider_message'] = message[:500]
        rows[model] = row
        print(json.dumps(row, ensure_ascii=False), flush=True)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({'checked_at_utc': datetime.now(timezone.utc).isoformat(),
                                    'models': list(rows.values())}, ensure_ascii=False, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
