"""Exercise evidence queries and reference validation without an API."""
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

from src.spatial.classifiers.evidence_agent import EvidenceReviewAgent
from src.spatial.domain import SpatialContour, SpaceTypePrediction


class FakeClient:
    def __init__(self, responses):
        self.responses = iter(responses)
        self.requests = []
        self.last_response = None
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    def create(self, **request):
        self.requests.append(request)
        self.last_response = next(self.responses, self.last_response)
        saved = {'choices': [{'finish_reason': 'stop', 'message': {
            'content': json.dumps(self.last_response)}}]}
        return SimpleNamespace(model_dump=lambda: saved)


class EvidenceAgentTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.contours = [
            SpatialContour('r1', [(0, 0), (4000, 0), (4000, 2000), (0, 2000)]),
            SpatialContour('r2', [(5000, 0), (7000, 0), (7000, 2000), (5000, 2000)]),
        ]
        self.initial = [SpaceTypePrediction('r1', ['Unknown']),
                        SpaceTypePrediction('r2', ['Bedroom'])]

    def run_review(self, plan, reviews=None):
        client = FakeClient([plan] + ([] if reviews is None else [{'reviews': reviews}]))
        agent = EvidenceReviewAgent(client, 'fake-model')
        result = agent.review(contours=self.contours, texts=[], components=[],
                              initial_predictions=self.initial, trace_dir=self.directory.name)
        return result, client

    @staticmethod
    def plan(rooms=('r1',)):
        return {'queries': [{'room_ids': list(rooms), 'kinds': ['geometry'],
                             'issue': 'missing_label'}]}

    @staticmethod
    def row(room='r1', refs=('r1:geometry',), types=('Corridor',)):
        return {'room_id': room, 'action': 'replace', 'types': list(types),
                'status': 'conflict_resolved', 'evidence_ids': list(refs)}

    def test_query_executes_tool_then_valid_replacement(self):
        result, client = self.run_review(self.plan(), [self.row()])
        self.assertEqual(result, {'r1': ['Corridor'], 'r2': ['Bedroom']})
        self.assertEqual(len(client.requests), 2)
        returned = json.loads(Path(self.directory.name, '02_tool_results.json').read_text(encoding='utf-8'))
        self.assertEqual(returned[0]['result']['r1']['geometry']['area_sqm'], 8.0)
        self.assertIn('r1:geometry', client.requests[1]['messages'][-1]['content'])

    def test_fabricated_reference_is_rejected(self):
        with self.assertRaisesRegex(ValueError, 'evidence not returned'):
            self.run_review(self.plan(), [self.row(refs=('invented:text',))])

    def test_other_queried_room_reference_cannot_be_borrowed(self):
        with self.assertRaisesRegex(ValueError, 'evidence not returned'):
            self.run_review(self.plan(('r1', 'r2')), [self.row(refs=('r2:geometry',)), self.row('r2', ('r2:geometry',))])

    def test_query_unknown_room_is_rejected_before_review(self):
        with self.assertRaisesRegex(ValueError, 'Invalid queried room IDs'):
            self.run_review(self.plan(('invented-room',)))

    def test_unqueried_room_revision_is_rejected(self):
        with self.assertRaisesRegex(ValueError, 'Unknown or repeated reviewed ID'):
            self.run_review(self.plan(), [self.row('r2', ('r2:geometry',))])

    def test_invalid_category_is_rejected(self):
        with self.assertRaisesRegex(ValueError, 'Invalid replacement categories'):
            self.run_review(self.plan(), [self.row(types=('InventedRoom',))])

    def test_no_queries_preserves_predictions_without_second_call(self):
        result, client = self.run_review({'queries': []})
        self.assertEqual(result, {'r1': ['Unknown'], 'r2': ['Bedroom']})
        self.assertEqual(len(client.requests), 1)


    def run_responses(self, responses):
        client = FakeClient(responses)
        agent = EvidenceReviewAgent(client, 'fake-model')
        result = agent.review(contours=self.contours, texts=[], components=[],
                              initial_predictions=self.initial, trace_dir=self.directory.name)
        return result, client

    def test_query_schema_repaired_once(self):
        result, client = self.run_responses([{'queries': {}}, {'queries': []}])
        self.assertEqual(result['r1'], ['Unknown'])
        self.assertEqual(len(client.requests), 2)
        self.assertTrue(Path(self.directory.name, '01_query_repair_response.json').exists())

    def test_review_reference_repaired_once(self):
        result, client = self.run_responses([
            self.plan(), {'reviews': [self.row(refs=('bad-id',))]},
            {'reviews': [self.row()]}])
        self.assertEqual(result['r1'], ['Corridor'])
        self.assertEqual(len(client.requests), 3)
        self.assertIn('r1:geometry', client.requests[-1]['messages'][-1]['content'])

    def test_failed_partial_review_does_not_mutate_initial(self):
        keep = {'room_id': 'r1', 'action': 'keep', 'types': ['Unknown'], 'evidence_ids': []}
        result, client = self.run_responses([
            self.plan(('r1', 'r2')),
            {'reviews': [self.row(), self.row('r2', refs=('bad-id',))]},
            {'reviews': [keep, self.row('r2', refs=('r2:geometry',), types=('Bathroom',))]}])
        self.assertEqual(result['r1'], ['Unknown'])
        self.assertEqual(result['r2'], ['Bathroom'])
        self.assertEqual(self.initial[0].types, ['Unknown'])
        self.assertEqual(len(client.requests), 3)


if __name__ == '__main__':
    unittest.main()
