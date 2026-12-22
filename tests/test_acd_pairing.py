import copy
import unittest
from unittest.mock import patch

from src.enricher.enricher_pipeline import GraphEnrichmentPipeline


class CompositeClassifier:
    supports_composite_split = True


class SemanticStub:
    calls = 0

    def __init__(self, graph, _texts, _client, classifier=None, **_kwargs):
        self.graph = graph
        self._classifier = classifier

    def execute_enrichment(self):
        type(self).calls += 1
        result = copy.deepcopy(self.graph)
        result['semantic_call'] = type(self).calls
        return result


class IdentityStage:
    def __init__(self, graph, **_kwargs):
        self.graph = graph

    def enrich(self):
        return self.graph

    def execute_enrichment(self):
        return self.graph


class ACDStub:
    def __init__(self, graph, *, enabled=True):
        self.graph = graph
        self.enabled = enabled

    def process(self):
        self.graph['acd_enabled'] = self.enabled
        return self.graph


class ACDPairingTests(unittest.TestCase):
    def test_one_semantic_stage_branches_from_same_graph(self):
        SemanticStub.calls = 0
        classifier = CompositeClassifier()
        with (patch('src.enricher.enricher_pipeline.SemanticEnricher', SemanticStub),
              patch('src.enricher.enricher_pipeline.GeometryEnricher', IdentityStage),
              patch('src.enricher.enricher_pipeline.ACDProcessor', ACDStub),
              patch('src.enricher.enricher_pipeline.TopologyEnricher', IdentityStage)):
            pipeline = GraphEnrichmentPipeline({'@graph': []}, [], classifier=classifier)
            pre = copy.deepcopy(pipeline.run_pre_acd())
            off = GraphEnrichmentPipeline(copy.deepcopy(pre), [], classifier=classifier)
            off_result = off.run_post_acd(acd_mode='off')
            pipeline.graph_data = copy.deepcopy(pre)
            on_result = pipeline.run_post_acd(acd_mode='on')
        self.assertEqual(SemanticStub.calls, 1)
        self.assertEqual(pre['semantic_call'], 1)
        self.assertFalse(off_result['acd_enabled'])
        self.assertTrue(on_result['acd_enabled'])
        self.assertNotIn('acd_enabled', pre)


if __name__ == '__main__':
    unittest.main()
