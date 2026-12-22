"""Offline integration contracts; no model or network calls."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from src.spatial.domain import SpatialContour, TextAnnotation, SpaceTypePrediction
from src.spatial.classifiers.evidence_tools import EvidenceTools
from src.spatial.classifiers import disagreement_evidence as module


def write(path, data):
    Path(path).write_text(json.dumps(data, ensure_ascii=False), encoding='utf-8')


def response(answer):
    return {'choices': [{'finish_reason': 'stop', 'message': {'content': json.dumps(answer)}}]}


class FakeContext:
    protocol_error = False
    api_error = False

    def __init__(self, **kwargs):
        pass

    def review(self, *, contours, texts, components, initial_predictions, trace_dir):
        tools = EvidenceTools(contours, texts, components, initial_predictions=initial_predictions)
        write(trace_dir / '01_query_request.json', {'messages': [{}, {
            'content': '全图摘要：' + json.dumps(tools.summary())}]})
        query = {'room_ids': ['B'], 'kinds': ['geometry']}
        write(trace_dir / '02_tool_results.json', [{'query': query, 'result': tools.query(**query)}])
        write(trace_dir / '03_review_response.json', response({'reviews': [{
            'room_id': 'B', 'action': 'replace', 'types': ['Bathroom'],
            'status': 'supported', 'evidence_ids': ['B:geometry']}]}))
        # The repair explicitly supplies a class despite the wrong action verb.
        write(trace_dir / '03_review_repair_response.json', response({'reviews': [{
            'room_id': 'B', 'action': 'keep', 'types': ['StudyRoom'],
            'status': 'insufficient_evidence', 'evidence_ids': []}]}))
        if self.api_error:
            raise RuntimeError('Provider unavailable')
        if self.protocol_error:
            raise ValueError('Unlabelled keep')
        return {'A': ['Bedroom'], 'B': ['Bathroom']}  # Must be ignored in favor of uniform saved-response normalization.


class FakeSage:
    def __init__(self):
        self.received = None

    def classify(self, **kwargs):
        self.received = kwargs
        return [SpaceTypePrediction('A', ['Bathroom']), SpaceTypePrediction('B', ['Kitchen'])]


class FakeCommittee:
    change_locked = False
    received = None

    def __init__(self, **kwargs):
        pass

    def review(self, **kwargs):
        FakeCommittee.received = kwargs
        return {'A': ['Bathroom' if self.change_locked else 'Bedroom'], 'B': ['Kitchen']}


class DisagreementEvidenceTests(unittest.TestCase):
    def setUp(self):
        FakeContext.protocol_error = FakeContext.api_error = False
        FakeCommittee.change_locked = False
        self.contours = [SpatialContour('A', [(0, 0), (2000, 0), (2000, 2000), (0, 2000)]),
                         SpatialContour('B', [(3000, 0), (5000, 0), (5000, 2000), (3000, 2000)])]
        self.texts = [TextAnnotation('卧室', (1000, 1000))]

    def run_case(self, directory):
        sage = FakeSage()
        with patch.object(module, 'EvidenceReviewAgentV2', FakeContext), \
             patch.object(module, 'CommitteeEvidenceAgent', FakeCommittee):
            classifier = module.DisagreementEvidenceClassifier(client=object(),
                         model='DeepSeek-V4-Flash-0731', sagee_classifier=sage)
            context = {'trace_dir': directory, 'graph': {'test_marker': True}}
            adjacent = {'A': ['B'], 'B': ['A']}
            predictions = classifier.classify(contours=self.contours, texts=self.texts,
                              components=[], adjacency=adjacent, context=context)
        return predictions, sage, context, adjacent

    def test_uniform_normalization_success_and_protocol_error(self):
        for protocol_error in (False, True):
            with self.subTest(protocol_error=protocol_error), tempfile.TemporaryDirectory() as directory:
                FakeContext.protocol_error = protocol_error
                predictions, sage, context, adjacent = self.run_case(directory)
                self.assertEqual([p.types for p in predictions], [['Bedroom'], ['Kitchen']])
                self.assertEqual([c.id for c in sage.received['contours']], ['A', 'B'])
                self.assertIs(sage.received['context'], context)
                self.assertIs(sage.received['adjacency'], adjacent)
                self.assertEqual(FakeCommittee.received['locked_ids'], {'A'})
                self.assertEqual(FakeCommittee.received['initial_predictions'][1].types, ['StudyRoom'])
                audit = json.loads((Path(directory) / 'context_stage/normalization_audit.json').read_text())
                self.assertEqual(audit['selected_response'], '03_review_repair_response.json')
                self.assertFalse(audit['reviews'][0]['grounded'])
                self.assertEqual(len(audit['normalization_events']), 1)

    def test_locked_room_cannot_be_changed_by_committee(self):
        FakeCommittee.change_locked = True
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError, 'locked or agreeing'):
                self.run_case(directory)

    def test_api_error_is_not_recovered_from_saved_response(self):
        FakeContext.api_error = True
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(RuntimeError, 'Provider unavailable'):
                self.run_case(directory)

    def test_explicit_trace_directory_required(self):
        with patch.object(module, 'EvidenceReviewAgentV2', FakeContext), \
             patch.object(module, 'CommitteeEvidenceAgent', FakeCommittee):
            classifier = module.DisagreementEvidenceClassifier(client=object(),
                         model='DeepSeek-V4-Flash-0731', sagee_classifier=FakeSage())
            with self.assertRaisesRegex(ValueError, 'trace_dir'):
                classifier.classify(contours=self.contours)


if __name__ == '__main__':
    unittest.main()
