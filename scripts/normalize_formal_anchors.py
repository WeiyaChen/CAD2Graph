"""Independent, auditable normalization of v3 CAD dictionary misses."""
import argparse

import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.run_full_evidence_benchmark import (
    settings, OpenAI, httpx, load_svg, parse_svg_texts, read, write, sha)
from src.spatial.classifiers.normalizers import DictionaryTextLabelNormalizer
from src.spatial.anchor_normalizer import request_for, validate

BENCH = ROOT / 'output/v3/bench'
SOURCE = BENCH / 'full_evidence_20261214'
DEST = BENCH / 'anchored_evidence_20261214'
MODELS = ('DeepSeek-V4-Flash-0731', 'Qwen3.7-Plus')


def svg_inputs(key):
    path = ROOT / 'input_data/v3/svg' / (key + '.svg')
    tree, _ = load_svg(str(path))
    texts = [{'text': row['text'], 'point': row['coords']} for row in parse_svg_texts(tree)
             if row['coords'] is not None]
    names = list(dict.fromkeys(row['text'] for row in texts if row['text'] and row['text'].strip()))
    known = DictionaryTextLabelNormalizer().normalize(names)
    return texts, [name for name in names if name not in known], sha(path)





def normalize(client, model, key, digest):
    _, names, actual = svg_inputs(key)
    assert digest == actual
    path = DEST / model / 'normalization' / (key + '.json')
    if path.exists():
        saved = read(path)
        assert saved['mapping'] == validate(saved, model, names, actual)
        return 'cached'
    request = request_for(model, names)
    for attempt in range(3):
        response = client.chat.completions.create(**request).model_dump() if names else None
        record = dict(svg_sha256=actual, request=request, response=response)
        try:
            record['mapping'] = validate(record, model, names, actual)
        except (ValueError, AssertionError):
            failed = path.parent.parent / 'invalid' / key
            write(failed / (str(len(list(failed.glob('*.json')))) + '.json'), record)
            if attempt == 2:
                raise
            continue
        write(path, record)
        return 'new' if names else 'empty'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--limit', type=int)
    parser.add_argument('--workers', type=int, default=8)
    args = parser.parse_args()
    jobs = []
    for model in MODELS:
        manifest = read(SOURCE / model / 'CDT/manifest.json')
        assert len(manifest['completed']) == 140 and manifest['status'] == 'completed'
        for key in sorted(manifest['completed'])[:args.limit]:
            jobs.append((model, key, manifest['identity']['source_sha256']['input_data/v3/svg/' + key + '.svg']))
    errors = []
    with OpenAI(api_key=settings.llm_api_key, base_url=settings.llm_base_url,
                http_client=httpx.Client(trust_env=False), timeout=120, max_retries=2) as client:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            tasks = {pool.submit(normalize, client, *job): job for job in jobs}
            for index, task in enumerate(as_completed(tasks), 1):
                try:
                    status = task.result()
                    if index % 20 == 0 or args.limit:
                        print(index, len(tasks), tasks[task][0], status, flush=True)
                except Exception as exc:
                    errors.append([*tasks[task][:2], type(exc).__name__, getattr(exc, 'status_code', None)])
                    print(errors[-1], flush=True)
    if errors:
        raise SystemExit('Failed drawings: ' + str(len(errors)))


if __name__ == '__main__':
    main()
