import unittest
from scripts.infer_sympoint_v2 import remove_dataset_padding


class PaddingContractTests(unittest.TestCase):
    def test_only_synthetic_padding_is_removed_and_indices_preserved(self):
        instances = [{'labels': 32, 'masks': [True, False, True] + [False] * 2045}]
        self.assertTrue(remove_dataset_padding(instances, 3))
        self.assertEqual(instances, [{'labels': 32, 'masks': [True, False, True]}])

    def test_full_size_input_is_unchanged(self):
        masks = [False] * 3000
        instances = [{'labels': 32, 'masks': masks}]
        self.assertFalse(remove_dataset_padding(instances, 3000))
        self.assertIs(instances[0]['masks'], masks)

    def test_unknown_mismatch_is_rejected(self):
        with self.assertRaises(ValueError):
            remove_dataset_padding([{'masks': [False] * 2049}], 3)


if __name__ == '__main__':
    unittest.main()
