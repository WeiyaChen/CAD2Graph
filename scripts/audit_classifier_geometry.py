"""Audit the frozen geometry used by the v3 classifier comparisons."""
from pathlib import Path
import hashlib
import json

ROOT = Path(__file__).resolve().parents[1]
BENCH = ROOT / 'output/v3/bench'


def main():
    sources = {}

    def geometry(path):
        data = path.read_bytes()
        sources[path.relative_to(ROOT).as_posix()] = hashlib.sha256(data).hexdigest()
        graph = json.loads(data)
        result = {}
        for node in graph['@graph']:
            types = node.get('@type', [])
            types = [types] if isinstance(types, str) else types
            if 'bot:Space' in types:
                value = node.get('geo:asWKT')
                result[node['@id']] = value.get('@value') if isinstance(value, dict) else value
        return result

    dirs = {
        'TextMatching': BENCH / 'common/e2e_CDT_TextMatching',
        'SAGE-E': BENCH / 'common/e2e_CDT_SAGEE',
        'TextMatching + SAGE-E': BENCH / 'text_sagee/e2e_CDT_TextSAGEE',
        'DeepSeek': BENCH / 'DeepSeek-V4-Flash-0731/ablation_acd_off_CDT_LLMMultiStage',
        'GLM': BENCH / 'GLM-5.3/ablation_acd_off_CDT_LLMMultiStage',
    }
    files = sorted(p.name for p in dirs['TextMatching'].glob('*.jsonld')
                   if not p.stem.endswith(('_raw', '_pre_acd')))
    assert len(files) == 140
    mismatches, total = [], 0
    for filename in files:
        reference = geometry(dirs['TextMatching'] / filename)
        total += len(reference)
        for name, directory in dirs.items():
            if geometry(directory / filename) != reference:
                mismatches.append({'drawing': filename, 'method': name})
    gt = {}
    for model in ('DeepSeek-V4-Flash-0731', 'GLM-5.3'):
        directory = BENCH / model / 'type_LLMMultiStage'
        changed, n_raw, n_final = [], 0, 0
        for filename in files:
            final_path = directory / filename
            raw = geometry(final_path.with_name(final_path.stem + '_raw.jsonld'))
            final = geometry(final_path)
            n_raw += len(raw)
            n_final += len(final)
            if raw != final:
                changed.append(filename)
        gt[model] = {'changed_drawings': changed, 'raw_spaces': n_raw, 'final_spaces': n_final}
    result = {'fixed_cdt': {'passed': not mismatches, 'n_drawings': len(files),
                          'spaces_per_method': total, 'methods': list(dirs),
                          'mismatches': mismatches},
              'historical_gt_geometry': gt, 'sources_sha256': sources,
              'audit_script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    out = BENCH / 'text_sagee/classifier_geometry_audit.json'
    if out.exists():
        raise FileExistsError('Preserve the existing audit before rerunning')
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps({k: v for k, v in result.items() if k != 'sources_sha256'}, ensure_ascii=False))
    assert not mismatches, mismatches


if __name__ == '__main__':
    main()
