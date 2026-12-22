"""Verify the frozen cascade by rerunning both classifiers on all 280 inputs."""
from __future__ import annotations

import contextlib
import datetime
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault('CAD2GRAPH_SKIP_DOTENV', '1')
os.environ.setdefault('CAD2GRAPH_CONFIG', str(ROOT / 'src/config/settings_v3.yaml'))

from scripts.run_text_sagee_benchmark import read, write, labels, spaces
from src.enricher.semantic_enricher import SemanticEnricher
from src.experiment.bench_metrics import drawing_key
from src.experiment.holdout import load_holdout, sha256
from src.io.svg_loader import load_svg
from src.io.svg_parser import parse_svg_texts
from src.spatial.classifiers.text_sagee import TextSageeClassifier
from src.spatial.sagee.labels import LabelSpace, fold_label


def main():
    output = ROOT / 'output/v3/bench/text_sagee'
    common = ROOT / 'output/v3/bench/common'
    manifest = read(output / 'manifest.json')
    label_path = ROOT / 'data/v3/cad2graph_sagee_gtc.labels.json'
    space = LabelSpace.load(str(label_path))
    route = load_holdout(ROOT / 'data/v3/holdout_gtc',
                         set(manifest['benchmark_keys']), label_path)
    classifiers = {}
    report = {'generated_at': datetime.datetime.now(datetime.timezone.utc).isoformat(),
              'source_files': {}, 'runs': {}, 'differences': []}
    for rel in ('scripts/verify_text_sagee_inference.py', 'src/io/svg_parser.py',
                'src/io/svg_loader.py', 'src/spatial/sagee/graph.py',
                'src/spatial/sagee/features.py', 'src/spatial/sagee/model.py',
                'src/spatial/classifiers/text_sagee.py'):
        report['source_files'][rel] = sha256(ROOT / rel)

    def predictions_to_labels(predictions):
        result = {}
        for prediction in predictions:
            if prediction.types and prediction.contour_id not in result:
                result[prediction.contour_id] = fold_label(prediction.types[0], space.folding)
        return result

    with (output / 'inference_verification.log').open('w', encoding='utf-8') as log:
        for prefix in ('type_', 'e2e_CDT_'):
            count = 0
            node_count = 0
            for path in sorted((common / (prefix + 'SAGEE')).glob('*_raw.jsonld')):
                key = drawing_key(str(path))
                if key not in route:
                    continue
                config = route[key]
                fold = config['fold']
                if fold not in classifiers:
                    classifiers[fold] = TextSageeClassifier(
                        weights=config['weights'], labels=config['labels'], norm=config['norm'])
                classifier = classifiers[fold]
                final_name = path.name.removesuffix('_raw.jsonld') + '.jsonld'
                svg = ROOT / 'input_data/v3/svg' / final_name.replace('.jsonld', '.svg')
                report['source_files'][svg.relative_to(ROOT).as_posix()] = sha256(svg)
                raw = read(path)
                with contextlib.redirect_stdout(log):
                    tree, _ = load_svg(str(svg))
                    texts = [{'text': elem['text'], 'point': elem['coords']}
                             for elem in parse_svg_texts(tree)]
                    engine = SemanticEnricher(raw, texts, classifier=classifier)
                    inputs = dict(contours=engine._build_contours(), texts=engine._build_texts(),
                                  components=engine._build_components(),
                                  context={'graph': raw, 'source_path': str(svg)})
                    text = classifier.text.classify(**inputs)
                    sage = classifier.sagee.classify(**inputs)
                    # Exercise the real registered classifier, not just the fusion helper.
                    cascade = classifier.classify(**inputs)
                for name, predictions, directory in (
                    ('TextMatching', text, common / (prefix + 'TextMatching')),
                    ('SAGEE', sage, common / (prefix + 'SAGEE')),
                    ('TextSAGEE', cascade, output / (prefix + 'TextSAGEE')),
                ):
                    actual = predictions_to_labels(predictions)
                    archived = spaces(read(directory / final_name))
                    for node_id in archived:
                        old_labels = labels(archived[node_id])
                        expected = fold_label(old_labels[0], space.folding) if old_labels else None
                        if actual.get(node_id) != expected:
                            report['differences'].append({
                                'run': prefix + name, 'drawing': key, 'space': node_id,
                                'live': actual.get(node_id), 'archived': expected})
                count += 1
                node_count += len(inputs['contours'])
                if count % 20 == 0:
                    print(f'{prefix}: {count}/140 live classifier checks', flush=True)
            report['runs'][prefix + 'TextSAGEE'] = {'n_drawings': count, 'n_nodes': node_count}
    report['passed'] = not report['differences'] and all(
        row['n_drawings'] == 140 for row in report['runs'].values())
    write(output / 'inference_verification.json', report)
    print(json.dumps({'passed': report['passed'], 'runs': report['runs'],
                      'differences': len(report['differences'])}, indent=2))
    if not report['passed']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
