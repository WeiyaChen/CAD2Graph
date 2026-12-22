import contextlib
import io
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from src.processor import process_single_drawing
from scripts.run_v2_sequence import bench, environment

ROOT = Path(__file__).resolve().parents[1]


class BenchmarkPreviewTests(unittest.TestCase):
    def test_skipping_previews_preserves_raw_and_enriched_graphs(self):
        workspace_temp = ROOT / 'output/v2/runtime/test_tmp'
        workspace_temp.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix='preview_', dir=workspace_temp) as folder:
            tmp = Path(folder)
            graph = {'@context': {}, '@graph': [{'@id': 'inst:Space_001', '@type': ['bot:Space']}]}
            raw = tmp / 'input_raw.jsonld'
            raw.write_text(json.dumps(graph), encoding='utf-8')
            outputs = []
            for skip in (False, True):
                output = tmp / str(skip)
                output.mkdir()
                pipeline = SimpleNamespace(run_all=lambda **kwargs: graph)
                with (patch.dict(os.environ, {'CAD2GRAPH_BENCH_SKIP_PREVIEW': '1' if skip else '0'}),
                      patch('src.processor.settings', SimpleNamespace(viz_dir=tmp)),
                      patch('src.processor.ElementExtractor') as extractor,
                      patch('src.processor.GraphEnrichmentPipeline', return_value=pipeline),
                      patch('src.processor.visualize_elements') as instance_viz,
                      patch('src.processor.JSONLDVisualizer') as graph_viz,
                      contextlib.redirect_stdout(io.StringIO())):
                    extractor.return_value.process.return_value = []
                    status = process_single_drawing(str(tmp / 'sample.svg'), output, None,
                                                    classifier=object(), raw_input=str(raw))
                    self.assertEqual(status, 'PASSED')
                    self.assertEqual(instance_viz.call_count, 0 if skip else 1)
                    self.assertEqual(graph_viz.call_count, 0 if skip else 1)
                outputs.append([(output / name).read_bytes()
                                for name in ('sample_raw.jsonld', 'sample.jsonld')])
            self.assertEqual(outputs[0], outputs[1])

    def test_llm_parallelism_is_bounded_and_does_not_enable_force(self):
        with patch.dict(os.environ, {}, clear=True):
            command = bench('output/v2/test', ['type_LLMMultiStage'], model='GLM-5.3')
            self.assertEqual(command[command.index('--workers') + 1], '2')
            self.assertNotIn('--force', command)
            self.assertEqual(environment()['CAD2GRAPH_BENCH_SKIP_PREVIEW'], '1')
        with patch.dict(os.environ, {'CAD2GRAPH_LLM_WORKERS': '100'}):
            command = bench('output/v2/test', ['type_LLMMultiStage'], model='GLM-5.3')
            self.assertEqual(command[command.index('--workers') + 1], '4')


if __name__ == '__main__':
    unittest.main()
