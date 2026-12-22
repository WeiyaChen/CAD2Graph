"""Spatial queries preserve ownership, geometry and input-only boundaries."""
import json
import unittest

from shapely.geometry import box

from src.spatial.classifiers.evidence_tools import EvidenceTools
from src.spatial.domain import SpatialContour, SpatialComponent, TextAnnotation, SpaceTypePrediction


class EvidenceToolsTests(unittest.TestCase):
    def make_tools(self):
        left = SpatialContour('a', list(box(0, 0, 4000, 2000).exterior.coords),
                              elements=['bed'], neighbors=['b'],
                              attributes={'gt_type': 'SECRET', 'node': {'bldg:type': 'SECRET'}})
        right = SpatialContour('b', list(box(4000, 0, 6000, 2000).exterior.coords))
        bed = SpatialComponent('bed', 'Furniture', 'bed', {'@value': 'POINT (1000 1000)'})
        door = SpatialComponent('door', 'Door', 'door', 'POINT (4000 1000)',
                                {'node': {'bot:interfaceOf': [{'@id': 'a'}, {'@id': 'b'}]}})
        texts = [TextAnnotation('卧室', (1000, 1000)),
                 TextAnnotation('厨房', (4500, 1000)),
                 TextAnnotation('边界字', (4000, 1000)),
                 TextAnnotation('很远', (20000, 1000))]
        return EvidenceTools([left, right], texts, [bed, door],
                             initial_predictions=[SpaceTypePrediction('a', ['Kitchen'])])

    def test_text_ownership_and_boundary_are_distinguished(self):
        tools = self.make_tools()
        rows = tools.query('a', 'nearby_texts')['a']['nearby_texts']['texts']
        by_text = {row['text']: row for row in rows}
        self.assertTrue(by_text['卧室']['inside'])
        self.assertEqual(by_text['厨房']['containing_rooms'], ['b'])
        self.assertEqual(by_text['厨房']['distance_to_polygon_mm'], 500)
        self.assertFalse(by_text['边界字']['inside'])
        self.assertNotIn('很远', by_text)

    def test_shape_units_neighbors_and_no_arbitrary_attributes(self):
        tools = self.make_tools()
        result = tools.query(['a'])['a']
        self.assertEqual(result['geometry']['area_sqm'], 8)
        self.assertEqual(result['geometry']['aspect_ratio'], 2)
        self.assertEqual(result['components'][0]['centroid_mm'], [1000, 1000])
        self.assertTrue(result['neighbors'][0]['connected_by_door'])
        self.assertEqual(result['neighbors'][0]['door_evidence_ids'], ['door'])
        self.assertNotIn('SECRET', json.dumps(tools.summary()) + json.dumps(result))
        self.assertEqual(tools.summary()['a']['initial_predictions'][0]['types'], ['Kitchen'])

    def test_invalid_geometry_and_queries_are_explicit(self):
        tools = EvidenceTools([SpatialContour('bad')])
        self.assertFalse(tools.query('bad', 'geometry')['bad']['geometry']['valid'])
        self.assertEqual(tools.query('absent')['absent']['error'], 'room_not_in_input')
        with self.assertRaises(ValueError):
            tools.query('bad', ['gt_label'])
        json.dumps(tools.query('bad'), allow_nan=False)


if __name__ == '__main__':
    unittest.main()
