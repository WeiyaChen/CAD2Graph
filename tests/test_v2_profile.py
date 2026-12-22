"""Ensure v2 uses isolated paths and v1 algorithms without silently reusing labels."""
import json
import os
from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import patch

from src.config.config import PROJECT_ROOT, Settings


class V2ProfileTests(unittest.TestCase):
    def test_v2_svg_gt_and_training_outputs_share_drawing_keys(self):
        from src.experiment.bench_metrics import drawing_key
        from scripts.export_sagee_dataset import _key
        for key, names in [
            ('liu_1t2_001', ['liu_1t2_001.svg', 'liu_1t2_001.dxf',
                             'liu_1t2_001_raw.jsonld', 'liu_1t2_001_gt.jsonld',
                             'liu_1t2_001_annotated_gt.jsonld']),
            ('2suite#1', ['2suite (1).svg', '2suite_annotated (1)_gt.jsonld']),
        ]:
            for name in names:
                self.assertEqual(drawing_key(name), key)
                self.assertEqual(_key(name), key)

    def test_algorithm_parameters_match_v1_and_outputs_are_isolated(self):
        v1 = Settings('src/config/settings.yaml')
        v2 = Settings('src/config/settings_v2.yaml')
        v3 = Settings('src/config/settings_v3.yaml')
        self.assertEqual(v1._cfg['spatial'], v2._cfg['spatial'])
        self.assertEqual(v2._cfg['spatial'], v3._cfg['spatial'])
        self.assertEqual(v2.dxf_dir, (PROJECT_ROOT.parent / '03_数据/cad_dataset_v2/raw').resolve())
        self.assertEqual(v2.dxf_gt_dir, (PROJECT_ROOT.parent / '03_数据/cad_dataset_v2/annotated').resolve())
        self.assertEqual(v3.dxf_dir, (PROJECT_ROOT.parent / '03_数据/cad_dataset_v3/raw').resolve())
        self.assertEqual(v3.dxf_gt_dir, (PROJECT_ROOT.parent / '03_数据/cad_dataset_v3/annotated').resolve())
        for name in ('svg_dir', 'pickle_dir', 'gt_dir', 'jsonld_dir', 'viz_dir', 'processed_dir'):
            with self.subTest(path=name):
                self.assertNotEqual(getattr(v1, name), getattr(v2, name))
        with patch.dict(os.environ, {'CAD2GRAPH_CONFIG': 'src/config/settings_v2.yaml'}):
            self.assertEqual(Settings().gt_dir, v2.gt_dir)
            self.assertEqual(Settings('src/config/settings.yaml').gt_dir, v1.gt_dir)

    def test_profile_semantics_in_fresh_process(self):
        code = '''
import json
from src.config.gt_constants import LAYER_SEMANTIC_MAP
from src.spatial.sagee.labels import folding_for
from src.spatial.classifiers.normalizers import DEFAULT_TEXT_DICTIONARY
from src.spatial.classifiers.prompts import STANDARD_SPACE_TYPES
print(json.dumps([LAYER_SEMANTIC_MAP.get('GT_水电机房'),
                  DEFAULT_TEXT_DICTIONARY.get('水井'),
                  folding_for('CORE').get('VentilationRoom'),
                  'EquipmentRoom' in STANDARD_SPACE_TYPES,
                  folding_for('CORE').get('SunRoom')]))
'''
        for profile, expected in [
            ('settings.yaml', [None, 'WaterRoom', 'ElectricalRoom', False, 'Balcony']),
            ('settings_v2.yaml', ['EquipmentRoom', 'EquipmentRoom', 'EquipmentRoom', True, 'Balcony']),
            ('settings_v3.yaml', ['EquipmentRoom', 'EquipmentRoom', 'EquipmentRoom', True, 'Balcony']),
        ]:
            env = dict(os.environ, CAD2GRAPH_CONFIG='src/config/' + profile,
                       CAD2GRAPH_SKIP_DOTENV='1', PYTHONIOENCODING='utf-8')
            result = subprocess.run([sys.executable, '-c', code], cwd=PROJECT_ROOT,
                                    env=env, check=True, capture_output=True, encoding='utf-8')
            self.assertEqual(json.loads(result.stdout), expected)


if __name__ == '__main__':
    unittest.main()
