"""V2 must query and classify unlabelled rooms without disturbing anchors."""
from pathlib import Path
import tempfile
import unittest

from src.spatial.classifiers.evidence_agent_v2 import EvidenceReviewAgentV2
from src.spatial.domain import SpatialContour, SpaceTypePrediction
from tests.test_evidence_agent import FakeClient


class EvidenceAgentV2Tests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.contours = [SpatialContour('r1', [(0, 0), (4000, 0), (4000, 2000), (0, 2000)]),
                         SpatialContour('r2', [(5000, 0), (7000, 0), (7000, 2000), (5000, 2000)])]
        self.initial = [SpaceTypePrediction('r2', ['Bedroom'])]

    @staticmethod
    def plan(rooms=('r1',)):
        return {'queries': [{'room_ids': list(rooms), 'kinds': ['geometry']}]}

    @staticmethod
    def replacement(ref='r1:geometry'):
        return {'room_id': 'r1', 'action': 'replace', 'types': ['Corridor'],
                'status': 'supported', 'evidence_ids': [ref]}

    def run_responses(self, responses):
        client = FakeClient(responses)
        result = EvidenceReviewAgentV2(client, 'fake-model').review(
            contours=self.contours, texts=[], components=[], initial_predictions=self.initial,
            trace_dir=self.directory.name)
        return result, client

    def test_all_unlabelled_rooms_must_be_queried(self):
        with self.assertRaisesRegex(ValueError, 'all unlabelled rooms must be queried'):
            self.run_responses([{'queries': []}])

    def test_missing_unlabelled_query_is_repaired_then_classified(self):
        result, client = self.run_responses([
            {'queries': []}, self.plan(), {'reviews': [self.replacement()]}])
        self.assertEqual(result, {'r1': ['Corridor'], 'r2': ['Bedroom']})
        self.assertEqual(len(client.requests), 3)
        self.assertTrue(Path(self.directory.name, '01_query_repair_response.json').exists())

    def test_queried_unlabelled_room_cannot_keep_empty_label(self):
        keep = {'room_id': 'r1', 'action': 'keep', 'types': [], 'evidence_ids': []}
        with self.assertRaisesRegex(ValueError, 'unlabelled room needs replace'):
            self.run_responses([self.plan(), {'reviews': [keep]}])

    def test_invalid_reference_repaired_without_losing_text_anchor(self):
        result, client = self.run_responses([self.plan(),
            {'reviews': [self.replacement('invented-id')]},
            {'reviews': [self.replacement()]}])
        self.assertEqual(result, {'r1': ['Corridor'], 'r2': ['Bedroom']})
        self.assertEqual(len(client.requests), 3)
        self.assertIn('r1:geometry', client.requests[-1]['messages'][-1]['content'])

    def test_text_keep_preserves_original_category_even_if_types_disagree(self):
        keep = {'room_id': 'r2', 'action': 'keep', 'types': ['Kitchen'], 'evidence_ids': []}
        result, client = self.run_responses([
            self.plan(('r1', 'r2')), {'reviews': [self.replacement(), keep]}])
        self.assertEqual(result['r2'], ['Bedroom'])
        self.assertEqual(len(client.requests), 2)

    def test_malformed_review_object_gets_one_repair(self):
        result, client = self.run_responses([
            self.plan(), {'reviews': [None]}, {'reviews': [self.replacement()]}])
        self.assertEqual(result['r1'], ['Corridor'])
        self.assertEqual(len(client.requests), 3)


if __name__ == '__main__':
    unittest.main()
