import unittest

from src.spatial.classifiers.frozen_anchors import preserve_dictionary_anchors
from src.spatial.domain import SpaceTypePrediction, TextAnnotation


class FrozenAnchorTests(unittest.TestCase):
    def test_anchor_order_metadata_and_unanchored_revisions(self):
        anchor = TextAnnotation('客厅', (1, 2), 'LivingRoom')
        initial = [SpaceTypePrediction('a', ['LivingRoom'], annotation=anchor),
                   SpaceTypePrediction('a', ['DiningRoom']), SpaceTypePrediction('b', [])]
        revised = [SpaceTypePrediction('a', ['Bedroom']),
                   SpaceTypePrediction('b', ['Kitchen', 'DiningRoom']),
                   SpaceTypePrediction('c', [])]
        result = preserve_dictionary_anchors(initial, revised)
        self.assertEqual([(p.contour_id, p.types) for p in result],
                         [('a', ['LivingRoom']), ('a', ['DiningRoom']),
                          ('b', ['Kitchen', 'DiningRoom']), ('c', [])])
        self.assertIs(result[0], initial[0])
        self.assertIs(result[0].annotation, anchor)
        self.assertIs(result[2], revised[1])
        self.assertEqual(initial[2].types, [])
        self.assertEqual(revised[0].types, ['Bedroom'])


if __name__ == '__main__':
    unittest.main()
