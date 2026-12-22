"""Checks that the cascade retains text decisions and full-graph GNN context."""
import unittest

from src.spatial.classifiers.text_sagee import TextSageeClassifier, text_first_predictions
from src.spatial.domain import SpaceTypePrediction, SpatialContour


class TextSageeTests(unittest.TestCase):
    def test_text_priority_multilabel_and_abstention(self):
        text = [SpaceTypePrediction('a', ['LivingRoom']),
                SpaceTypePrediction('a', ['DiningRoom']),
                SpaceTypePrediction('c', [])]
        sage = [SpaceTypePrediction('a', ['Bedroom']),
                SpaceTypePrediction('b', ['Kitchen']),
                SpaceTypePrediction('c', ['Bathroom'])]
        result = text_first_predictions(text, sage)
        self.assertEqual([(p.contour_id, p.types) for p in result], [
            ('a', ['LivingRoom']), ('a', ['DiningRoom']),
            ('b', ['Kitchen']), ('c', ['Bathroom'])])

    def test_sagee_receives_full_graph(self):
        class Stub:
            def __init__(self, predictions):
                self.predictions = predictions
                self.inputs = None

            def classify(self, **inputs):
                self.inputs = inputs
                return self.predictions

        classifier = TextSageeClassifier()
        classifier.text = Stub([SpaceTypePrediction('a', ['Bedroom'])])
        classifier.sagee = Stub([SpaceTypePrediction('a', ['Kitchen']),
                                 SpaceTypePrediction('b', ['Bathroom'])])
        contours = [SpatialContour('a'), SpatialContour('b')]
        adjacency = {'a': ['b'], 'b': ['a']}
        result = classifier.classify(contours=contours, adjacency=adjacency)
        self.assertIs(classifier.sagee.inputs['contours'], contours)
        self.assertIs(classifier.sagee.inputs['adjacency'], adjacency)
        self.assertEqual([p.types for p in result], [['Bedroom'], ['Bathroom']])
        self.assertFalse(classifier.supports_composite_split)


if __name__ == '__main__':
    unittest.main()
