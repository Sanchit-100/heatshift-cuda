import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]


def run_cli(*arguments):
    return subprocess.run(
        [sys.executable, str(ROOT / "heatshift.py"), *map(str, arguments)],
        capture_output=True, text=True, cwd=ROOT, timeout=120,
    )


class CliTests(unittest.TestCase):
    def test_generate_process_and_reload_outputs(self):
        with tempfile.TemporaryDirectory() as directory:
            scene = Path(directory) / "scene.npz"
            output = Path(directory) / "results"
            generated = run_cli("generate", "--width", 63, "--height", 49, "--output", scene)
            self.assertEqual(generated.returncode, 0, generated.stderr)
            processed = run_cli("run", "--input", scene, "--output", output, "--repeats", 1)
            self.assertEqual(processed.returncode, 0, processed.stderr)
            metrics = json.loads((output / "metrics.json").read_text())
            self.assertEqual(metrics["validation"], "PASS")
            self.assertEqual(metrics["pixels"], 63 * 49)
            with np.load(output / "result.npz") as result:
                self.assertEqual(result["mask"].shape, (49, 63))
                self.assertGreater(int(result["mask"].sum()), 0)
            self.assertGreater((output / "comparison.png").stat().st_size, 1000)

    def test_malformed_input_fails_without_success_artifacts(self):
        with tempfile.TemporaryDirectory() as directory:
            scene = Path(directory) / "bad.npz"
            output = Path(directory) / "results"
            np.savez(scene, before=np.ones((2, 2)))
            process = run_cli("run", "--input", scene, "--output", output)
            self.assertNotEqual(process.returncode, 0)
            self.assertIn("must include", process.stderr)
            self.assertFalse(output.exists())

    def test_multiple_frame_pairs_exported_in_one_benchmark(self):
        with tempfile.TemporaryDirectory() as directory:
            process = run_cli(
                "benchmark", "--sizes", 32, 64, "--repeats", 1, "--output", directory
            )
            self.assertEqual(process.returncode, 0, process.stderr)
            report = json.loads((Path(directory) / "benchmark.json").read_text())
            self.assertEqual([row["pixels"] for row in report["results"]], [1024, 4096])
            self.assertTrue(all(row["validation"] == "PASS" for row in report["results"]))


if __name__ == "__main__":
    unittest.main()
