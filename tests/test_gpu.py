import unittest

import cupy as cp
import numpy as np

from processing import GpuPipeline, Settings, evaluate, generate_scene, process_cpu


class GpuTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if cp.cuda.runtime.getDeviceCount() < 1:
            raise RuntimeError("GPU tests require a real CUDA device; no silent skips")

    def test_partial_tiles_tiny_frames_and_maximum_halo(self):
        rng = np.random.default_rng(8)
        for shape in ((1, 1), (2, 3), (17, 35)):
            for radius in (0, 3, 8):
                with self.subTest(shape=shape, radius=radius):
                    before = rng.uniform(20, 30, shape).astype(np.float32)
                    after = before + 2
                    if shape != (1, 1):
                        after[0, 0] += 35
                    settings = Settings(radius=radius)
                    pipeline = GpuPipeline(shape, settings)
                    pipeline.upload(before, after)
                    pipeline.execute()
                    actual = pipeline.download()
                    expected = process_cpu(before, after, settings)
                    np.testing.assert_allclose(actual[0], expected[0], atol=1e-4, rtol=0)
                    np.testing.assert_allclose(actual[1], expected[1], atol=1e-4, rtol=0)
                    np.testing.assert_array_equal(actual[2], expected[2])
                    self.assertAlmostEqual(actual[3], expected[3], places=5)

    def test_large_scene_quality_and_cpu_gpu_agreement(self):
        before, after, truth = generate_scene(257, 193)
        result, metrics = evaluate(before, after, Settings(), repeats=2)
        self.assertEqual(metrics["mask_mismatches"], 0)
        self.assertGreater(int(result[2].sum()), 100)
        from processing import detection_quality
        self.assertGreater(detection_quality(result[2], truth)["intersection_over_union"], 0.9)

    def test_inclusive_threshold_and_even_pixel_median(self):
        before = np.full((2, 2), 20, dtype=np.float32)
        after = np.array([[20, 22], [24, 40]], dtype=np.float32)
        pipeline = GpuPipeline(before.shape, Settings(0, 17, 40))
        pipeline.upload(before, after)
        pipeline.execute()
        result = pipeline.download()
        self.assertEqual(result[3], 3)
        self.assertEqual(result[2][1, 1], 1)


if __name__ == "__main__":
    unittest.main()
