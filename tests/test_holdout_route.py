import io
import json
import os
import unittest
from pathlib import Path
from unittest.mock import patch

from src.experiment.holdout import load_holdout
from scripts.run_benchmark import ROOT
from src.spatial.classifiers.sagee import SageeClassifier


class HoldoutRouteTests(unittest.TestCase):
    def setUp(self):
        self.folds = Path(ROOT) / 'data' / 'holdout_gtc'
        self.labels = Path(ROOT) / 'data' / 'cad2graph_sagee_gtc.labels.json'
        # The exported graph index is independent of the fold manifest.
        index = self.labels.with_name('cad2graph_sagee_gtc.graphs.json')
        self.keys = {g['key'] for g in json.loads(index.read_text(encoding='utf-8'))['graphs']}

    def test_stale_absolute_paths_are_resolved_to_local_fold(self):
        route = load_holdout(self.folds, self.keys, self.labels)
        self.assertEqual(len(route), 39)
        self.assertEqual({row['fold'] for row in route.values()}, {1, 2, 3, 4, 5})
        self.assertTrue(all(Path(row['weights']).parent == self.folds for row in route.values()))
        self.assertTrue(all(len(row['weights_sha256']) == 64 for row in route.values()))

    def test_missing_or_duplicate_test_key_fails(self):
        manifest_path = self.folds / 'folds.json'
        manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
        original_open = Path.open
        for change in ('missing', 'duplicate'):
            with self.subTest(change=change):
                altered = json.loads(json.dumps(manifest))
                if change == 'missing':
                    altered['folds'][0]['test_keys'].pop()
                else:
                    altered['folds'][1]['test_keys'][0] = altered['folds'][0]['test_keys'][0]

                def controlled_open(path, *args, **kwargs):
                    if path == manifest_path:
                        return io.StringIO(json.dumps(altered))
                    return original_open(path, *args, **kwargs)

                with patch.object(Path, 'open', controlled_open):
                    with self.assertRaises(ValueError):
                        load_holdout(self.folds, self.keys, self.labels)

    def test_benchmark_rejects_deployment_weight_even_if_configured(self):
        with patch.dict(os.environ, {'CAD2GRAPH_BENCH_STRICT': '1',
                                      'SAGEE_WEIGHTS': 'sagee_gtc.npz'}):
            with self.assertRaises(RuntimeError):
                SageeClassifier(weights='fold_1.npz')


if __name__ == '__main__':
    unittest.main()
