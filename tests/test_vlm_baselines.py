import unittest
from pathlib import Path
from unittest.mock import patch
from types import SimpleNamespace

from src.spatial.classifiers.vlm import VLMClassifier
from src.spatial.contours.vlm import VLMContourExtractor
from src.spatial.domain import SpatialContour, TextAnnotation
from src.experiment.bench_metrics import adjacency_metrics
from src.vlm.media import CoordinateFrame, frame_for_path
from src.vlm.schema import payload_to_jsonld
from src.vlm.gateway import VLMJsonGateway
from src.vlm.direct import PROMPT, PROMPT_V2


class FakeGateway:
    def __init__(self, payload):
        self.payload = payload

    def ask_json(self, *_args, **_kwargs):
        return self.payload


class VLMBaselineTests(unittest.TestCase):
    def test_cropped_svg_keeps_original_drawing_coordinates(self):
        original = CoordinateFrame('svg', 0, 0, 140, 140, .01)
        cropped = CoordinateFrame('svg', 20, 30, 40, 50, .01,
                                  drawing_y_reference=140)
        self.assertEqual(cropped.normalized_to_world((0, 0)),
                         original.normalized_to_world((20/140, 30/140)))
        self.assertEqual(cropped.normalized_to_world((1, 1)),
                         original.normalized_to_world((60/140, 80/140)))

    def test_empty_prediction_is_scored_with_gt_in_denominator(self):
        import tempfile
        import json
        import shutil
        from scripts.evaluate_benchmark import evaluate_contour, evaluate_type
        from src.spatial.sagee.labels import LabelSpace
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent) as folder:
            base=Path(folder);gt=base/'gt';pred=base/'pred'
            gt.mkdir();pred.mkdir()
            shutil.copy2(self.fixtures/'topology_gt.jsonld',gt/'empty_gt.jsonld')
            (pred/'empty.jsonld').write_text(json.dumps({'@graph':[]}),encoding='utf-8')
            run={'dir':str(pred)}
            contour=evaluate_contour(run,str(gt),['empty'],.3,raw=False)
            self.assertEqual(contour['n_drawings'],1)
            self.assertGreater(contour['aggregate']['n_gt'],0)
            self.assertEqual(contour['aggregate']['coverage'],0)
            labels=LabelSpace.load(Path(__file__).resolve().parents[1]/'data/v2/cad2graph_sagee_gtc.labels.json')
            types=evaluate_type(run,str(gt),['empty'],labels,.3)
            self.assertGreater(types['aggregate']['n_gt'],0)
            self.assertEqual(types['aggregate']['accuracy'],0)

    def test_repair_ignores_remote_primitive_without_editing_source(self):
        import tempfile
        from src.vlm.render_repair import repair_svg
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent) as folder:
            directory = Path(folder)
            source = directory/'test.svg'
            paths = ''.join('<path d="M %s,135 L %s,138" stroke="black"/>' % (38+i*.2, 38+i*.2)
                            for i in range(16))
            text = '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 140 140" scale=".01">'+paths+'<path d="M 130,2 L 131,2" stroke="black"/></svg>'
            source.write_text(text,encoding='utf-8')
            _,frame,meta = repair_svg(source,directory/'test.png',directory/'meta.json')
            self.assertEqual(source.read_text(encoding='utf-8'),text)
            self.assertLess(frame.view_width,10)
            self.assertGreater(frame.view_y,130)
            self.assertEqual(frame.drawing_y_reference,140)
            self.assertTrue(meta['used_dominant_component'])
            self.assertFalse(meta['uses_gt'])

    def test_strict_gateway_rejects_truncated_json(self):
        response = SimpleNamespace(choices=[SimpleNamespace(
            message=SimpleNamespace(content='{"spaces": []}'), finish_reason='length')])
        client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(
            create=lambda **kwargs: response)))
        with self.assertRaises(ValueError):
            VLMJsonGateway(client, 'Qwen3.7-Plus', strict=True).ask_json(
                'test', [], system_prompt='test')

    def test_v2_direct_classes_preserve_v1_prompt(self):
        self.assertIn('StudyRoom, WaterRoom.', PROMPT)
        self.assertNotIn('ElectricalRoom', PROMPT_V2)
        self.assertIn('SunRoom, PublicCorridor, VentilationRoom', PROMPT_V2)
        self.assertIn('Corridor is indoor circulation only', PROMPT_V2)

    @property
    def fixtures(self):
        return Path(__file__).parent / "fixtures"

    def test_svg_coordinate_frame(self):
        path = self.fixtures / "frame.svg"
        frame = frame_for_path(path)
        self.assertEqual(frame.normalized_to_world((0.5, 0.25)), (700.0, 1050.0))

    def test_direct_payload_to_jsonld(self):
        graph = payload_to_jsonld({"spaces": [{
            "id": "Space_001", "types": ["Bedroom"],
            "polygon": [[0, 0], [1, 0], [1, 1], [0, 1]], "neighbors": [],
        }]}, CoordinateFrame())
        self.assertEqual(len(graph["@graph"]), 1)
        self.assertIn("bldg:Bedroom", graph["@graph"][0]["@type"])

    def test_vlm_contour_maps_normalized_polygon(self):
        extractor = VLMContourExtractor(gateway=FakeGateway({"spaces": [{
            "polygon": [[0, 0], [1, 0], [1, 1], [0, 1]],
        }]}))
        source = self.fixtures / "frame.svg"
        with patch("src.spatial.contours.vlm.prepare_images", return_value=["data:image/png;base64,x"]):
            contours = extractor.extract(context={"source_path": str(source)})
        self.assertEqual(len(contours), 1)
        self.assertEqual(contours[0].geometry[0], (0.0, 1400.0))
        self.assertEqual(contours[0].geometry[2], (1400.0, 0.0))

    def test_vlm_classifier_filters_ids_and_labels(self):
        classifier = VLMClassifier(gateway=FakeGateway({"predictions": [
            {"contour_id": "inst:Space_001", "type": "Bedroom", "confidence": 0.9},
            {"contour_id": "inst:Missing", "type": "Bedroom", "confidence": 1.0},
        ]}))
        contour = SpatialContour("inst:Space_001", [(0, 0), (1, 0), (1, 1), (0, 0)])
        predictions = classifier.classify(
            contours=[contour], texts=[TextAnnotation("卧室", (0.5, 0.5))])
        self.assertEqual([(p.contour_id, p.types) for p in predictions],
                         [("inst:Space_001", ["Bedroom"])])

    def test_adjacency_metric_aligns_system_to_gt(self):
        result = adjacency_metrics(
            str(self.fixtures / "topology_sys.jsonld"),
            str(self.fixtures / "topology_gt.jsonld"),
        )
        self.assertEqual((result["tp"], result["fp"], result["fn"]), (1, 0, 0))
        self.assertEqual(result["f1"], 1.0)

    def test_gt_adjacency_self_check_with_duplicate_polygons(self):
        import json
        import tempfile

        graph = json.loads((self.fixtures / 'topology_gt.jsonld').read_text(encoding='utf-8'))
        # Same polygon as A, distinct ID and edge to B. An IoU-only match loses one edge.
        graph['@graph'].append({**graph['@graph'][0], '@id': 'gt:C'})
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'duplicate.jsonld'
            path.write_text(json.dumps(graph), encoding='utf-8')
            result = adjacency_metrics(str(path), str(path))
        self.assertEqual((result['tp'], result['fp'], result['fn']), (2, 0, 0))


if __name__ == "__main__":
    unittest.main()
