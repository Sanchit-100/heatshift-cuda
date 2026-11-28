import unittest

import numpy as np

from processing import Settings, box_filter, detection_quality, process_cpu, validate_frames


class ProcessingTests(unittest.TestCase):
    def test_ambient_warming_and_stable_hot_source_are_rejected(self):
        before = np.full((19, 23), 25, dtype=np.float32)
        before[2:7, 2:7] = 70
        after = before + 2
        _, change, mask, drift = process_cpu(before, after, Settings())
        self.assertEqual(drift, 2)
        np.testing.assert_allclose(change, 0, atol=1e-5)
        self.assertEqual(int(mask.sum()), 0)

    def test_new_hotspot_detected_but_isolated_sensor_spike_suppressed(self):
        before = np.full((48, 48), 25, dtype=np.float32)
        after = before + 2
        after[20:32, 20:32] += 35
        after[5, 5] += 60
        _, _, mask, _ = process_cpu(before, after, Settings())
        self.assertEqual(mask[25, 25], 1)
        self.assertEqual(mask[5, 5], 0)

    def test_clamped_boundary_filter(self):
        frame = np.array([[1, 2], [3, 4]], dtype=np.float32)
        expected = np.array([[2, 7 / 3], [8 / 3, 3]], dtype=np.float32)
        np.testing.assert_allclose(box_filter(frame, 1), expected, atol=1e-6)

    def test_invalid_inputs_and_settings_are_rejected(self):
        for before, after in (
            (np.empty((0, 1)), np.empty((0, 1))),
            (np.ones((2, 2)), np.ones((2, 3))),
            (np.array([[np.nan]]), np.ones((1, 1))),
            (np.array([[1e50]]), np.ones((1, 1))),
            (np.array([[1 + 2j]]), np.ones((1, 1))),
        ):
            with self.subTest(shape=before.shape):
                with self.assertRaises(ValueError):
                    validate_frames(before, after)
        for settings in (
            {"radius": 9}, {"radius": -1}, {"min_rise": 0},
            {"min_rise": float("nan")}, {"min_temperature": float("inf")},
        ):
            with self.subTest(settings=settings):
                with self.assertRaises(ValueError):
                    Settings(**settings)

    def test_quality_counts_and_invalid_truth(self):
        mask = np.array([[1, 1], [0, 0]], dtype=np.uint8)
        truth = np.array([[1, 0], [1, 0]], dtype=np.uint8)
        quality = detection_quality(mask, truth)
        self.assertEqual(quality["precision"], 0.5)
        self.assertEqual(quality["recall"], 0.5)
        self.assertAlmostEqual(quality["intersection_over_union"], 1 / 3)
        with self.assertRaises(ValueError):
            detection_quality(mask, np.full((2, 2), 2))


if __name__ == "__main__":
    unittest.main()
