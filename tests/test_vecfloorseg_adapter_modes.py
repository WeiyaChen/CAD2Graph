import tempfile
import unittest

from shapely.geometry import LineString, Polygon

from src.spatial.contours.vecfloorseg import VecFloorSegContourExtractor
from src.spatial.vecfloorseg.geometry import build_spec
from src.spatial.vecfloorseg.postprocess import (
    CANDIDATE_ROOM_LABELS,
    CURRENT_ROOM_LABELS,
)


class VecFloorSegAdapterModeTests(unittest.TestCase):
    def _spec(self, mode):
        wall = LineString([(0, 0), (1000, 0)])
        door = Polygon([(10, 10), (20, 10), (20, 20), (10, 20)])
        window = Polygon([(30, 10), (40, 10), (40, 20), (30, 20)])
        return build_spec('test', [wall], [door], [window], tempfile.gettempdir(),
                          tempfile.gettempdir(), adapter_mode=mode,
                          max_extend_ratio=3.0)

    def test_current_preserves_closed_rings_and_slots(self):
        spec = self._spec('current')
        self.assertEqual(5, len(spec['doors_px'][0]))
        self.assertEqual(spec['doors_px'], spec['slot_doors_px'])
        self.assertEqual(spec['windows_px'], spec['slot_windows_px'])

    def test_candidate_opens_rings_and_swaps_slots(self):
        spec = self._spec('candidate')
        self.assertEqual(4, len(spec['doors_px'][0]))
        self.assertEqual(4, len(spec['windows_px'][0]))
        self.assertEqual(spec['windows_px'], spec['slot_doors_px'])
        self.assertEqual(spec['doors_px'], spec['slot_windows_px'])
        self.assertEqual(3.0, spec['max_extend_ratio'])

    def test_mode_defaults_are_reversible(self):
        current = VecFloorSegContourExtractor(adapter_mode='current')
        candidate = VecFloorSegContourExtractor(adapter_mode='candidate')
        self.assertTrue(current.apply_shape_filter)
        self.assertFalse(candidate.apply_shape_filter)
        self.assertNotIn(1, CURRENT_ROOM_LABELS)
        self.assertIn(1, CANDIDATE_ROOM_LABELS)
        self.assertEqual(64, len(candidate._adapter_source_sha256()))

    def test_default_retains_upstream_openings_and_outdoor(self):
        from src.spatial.vecfloorseg.postprocess import DEFAULT_INSTANCE_LABELS

        extractor = VecFloorSegContourExtractor()
        self.assertEqual(extractor.adapter_mode, 'candidate')
        self.assertFalse(extractor.apply_shape_filter)
        self.assertIn(1, DEFAULT_INSTANCE_LABELS)
        wall = LineString([(0, 0), (1000, 0)])
        door = Polygon([(10, 10), (20, 10), (20, 20), (10, 20)])
        spec = build_spec('test', [wall], [door], [], '.', '.')
        self.assertEqual(len(spec['slot_windows_px'][0]), 4)
        self.assertEqual(spec['slot_doors_px'], [])

    def test_invalid_mode_is_rejected(self):
        with self.assertRaises(ValueError):
            VecFloorSegContourExtractor(adapter_mode='unknown')


if __name__ == '__main__':
    unittest.main()
