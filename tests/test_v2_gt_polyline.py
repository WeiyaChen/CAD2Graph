"""Exercise the actual v2 DXF->GT builder with both DXF polyline representations."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import ezdxf
import yaml

ROOT = Path(__file__).resolve().parents[1]


class V2GTPolylineTests(unittest.TestCase):
    def test_old_and_lightweight_polylines_both_produce_gt_rooms(self):
        workspace_temp = ROOT / 'output/v2/runtime/test_tmp'
        workspace_temp.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix='gt_polyline_', dir=workspace_temp) as folder:
            tmp = Path(folder)
            doc = ezdxf.new()
            doc.layers.new('GT_卧室')
            model = doc.modelspace()
            model.add_lwpolyline([(0, 0), (10000, 0), (10000, 10000), (0, 10000)],
                                 close=True, dxfattribs={'layer': 'GT_卧室'})
            model.add_polyline2d([(20000, 0), (30000, 0), (30000, 10000), (20000, 10000)],
                                close=True, dxfattribs={'layer': 'GT_卧室'})
            source = tmp / 'fixture_annotated.dxf'
            doc.saveas(source)
            cfg = yaml.safe_load((ROOT / 'src/config/settings_v2.yaml').read_text(encoding='utf-8'))
            cfg['input_data']['dxf'] = str(tmp / 'raw')
            cfg['output']['gt'] = str(tmp / 'gt')
            cfg['output']['viz'] = str(tmp / 'viz')
            config = tmp / 'settings.yaml'
            config.write_text(yaml.safe_dump(cfg, allow_unicode=True), encoding='utf-8')
            env = dict(os.environ, CAD2GRAPH_CONFIG=str(config), CAD2GRAPH_SKIP_DOTENV='1',
                       PYTHONIOENCODING='utf-8', MPLBACKEND='Agg')
            code = 'from src.experiment.ground_truth_creator import build_graph_from_dxf; import sys; sys.exit(0 if build_graph_from_dxf(sys.argv[1]) == "OK" else 1)'
            subprocess.run([sys.executable, '-c', code, str(source)], cwd=ROOT, env=env,
                           check=True, capture_output=True, encoding='utf-8')
            data = json.loads((tmp / 'gt/fixture_gt.jsonld').read_text(encoding='utf-8'))
            rooms = [n for n in data['@graph'] if 'bot:Space' in n.get('@type', [])]
            self.assertEqual(len(rooms), 2)
            self.assertTrue(all('bldg:Bedroom' in n['@type'] for n in rooms))
            diagnostics = json.loads((tmp / 'gt/fixture_gt_rejections.json').read_text(encoding='utf-8'))
            self.assertEqual(diagnostics['rejected_room_outlines'], [])


if __name__ == '__main__':
    unittest.main()
