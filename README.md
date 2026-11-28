# HeatShift: CUDA Thermal-Change Screening

**Public repository:** https://github.com/Sanchit-100/heatshift-cuda

HeatShift compares two aligned temperature images to find **newly emerging
hotspots**, rather than flagging every already-warm object. Custom CUDA C++
kernels denoise both frames and classify changes; a GPU median estimates
scene-wide ambient warming. Python provides the CLI, data generation, validation,
and exports. This is actual NVIDIA GPU computation, not Python multithreading.

**Educational prototype only:** synthetic validation does not establish wildfire
detection performance. Do not use this software for emergency decisions.

![Actual GPU output](artifacts/demo/comparison.png)

## Environment and installation

Verified outside Coursera Labs on Windows 11, Python 3.13.2, NVIDIA GTX 1650
(4 GB, compute capability 7.5), driver 592.82, CUDA runtime 12.9, CuPy 14.2.0.
An NVIDIA GPU and compatible driver are required. No CPU fallback is provided.
The four-size benchmark was verified on a 4 GB GPU; smaller devices may need
smaller images. Non-NVIDIA GPUs are not supported.

1. Install [64-bit Python 3.13](https://www.python.org/downloads/) and a compatible
   [NVIDIA driver](https://www.nvidia.com/Download/index.aspx).
2. Extract or clone this project and open PowerShell in its root.
3. Install the isolated environment and verify the GPU:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\setup.ps1
```

If the Python launcher is unavailable, pass an installed interpreter:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\setup.ps1 -Python "C:\path\to\python.exe"
```

The pinned `cupy-cuda12x[ctk]` package installs CUDA runtime libraries and NVRTC
inside `.venv`. A separate system-wide CUDA Toolkit, `nvcc`, and Visual Studio
are **not** needed. Allow several GB of disk space for the environment and pip
cache. Do not install multiple CuPy variants into the same environment.

CuPy may print `CUDA path could not be detected` on Windows with pip-installed
CUDA components. This warning occurred in the verified run; component discovery
still succeeded. Do not ignore a real device, library, or compilation error:
`info` and the GPU tests must succeed.

## Build and execute

The CUDA kernels are compiled at runtime by NVRTC when `GpuPipeline` loads
`kernels.cu`. A first run includes compilation/warm-up; later runs use CuPy's cache.

Run the complete verification, demo, and benchmark:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\run.ps1 -Repeats 7
```

Or run individual commands:

```powershell
.\.venv\Scripts\python.exe heatshift.py info
.\.venv\Scripts\python.exe heatshift.py generate --width 1024 --height 1024 --seed 42 --output data\scene.npz
.\.venv\Scripts\python.exe heatshift.py run --input data\scene.npz --output artifacts\demo --radius 3 --min-rise 6 --min-temperature 40 --repeats 7
.\.venv\Scripts\python.exe heatshift.py benchmark --sizes 512 1024 2048 4096 --repeats 7
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

`--help` documents every subcommand. Radius accepts 0 through 8; dimensions and
repeat counts must be positive, and generated scenes must be at least 16 x 16.
Invalid input and failed CPU/GPU comparisons return a nonzero exit code.

The included [Makefile](Makefile) offers `setup`, `build`, `test`, `demo`, and
`benchmark` targets for environments with GNU Make. For example:

```powershell
mingw32-make build PYTHON=.\.venv\Scripts\python.exe
```

Linux users can create a Python virtual environment, install `requirements.txt`,
and use the same CLI or Makefile with an NVIDIA driver. Linux execution has not
been verified here; the PowerShell presentation helper is Windows-specific.

## Input and output

An input `.npz` contains:

| Key | Meaning |
| --- | --- |
| `before` | Nonempty 2D real-valued Celsius temperatures |
| `after` | Same shape, aligned coordinates, later observation |
| `truth` | Optional same-shaped binary reference mask |

Values must be finite and safely representable for float32 accumulation.
The program converts accepted frames to contiguous float32 arrays. The supplied
generator is deterministic and needs no external data or image licenses.
To use real data, save aligned temperature rasters as `before` and `after` with
`numpy.savez_compressed`; ordinary RGB pixels are not temperatures.

The demo exports:

- `01_before.png`, `02_after.png`, `03_hotspots.png`, and `comparison.png`.
- `result.npz`: `smoothed_after`, `corrected_change`, and binary `mask`.
- `hotspots.csv`: every detected row, column, temperature, and corrected rise.
- `metrics.json` and `execution.log`: device, settings, timings, and validation.

Input data and output artifacts are included so reviewers can inspect and
regenerate the experiment without relying on screenshots alone.

## Algorithm and CUDA design

For raw frames `B` and `A`, estimate drift `d = median(A - B)` on the GPU.
Apply a separable box filter to each image with clamped image boundaries.
For filtered frames `Bs` and `As`, compute:

```text
corrected_change = As - Bs - d
hotspot = corrected_change >= min_rise AND As >= min_temperature
```

The default filter is 7 x 7. The horizontal and vertical CUDA kernels use 16 x 16
blocks, shared-memory halo tiles, and cooperative loads for both observations.
The classification kernel assigns one decision per pixel. A 7 x 7 direct filter
would read 49 neighbors per frame per output; separability requires 7 + 7.
All threads reach the tile barrier before out-of-bounds threads return.

The CUDA source uses Google-style names, indentation, and braces. The host
application is Python, which the assignment permits, and follows Python naming
conventions rather than pretending the entire project is C++.

## Verified results

Actual saved benchmark, seven repetitions per size:

| Frame size | CPU ms | GPU-resident ms | GPU with transfers ms |
| --- | ---: | ---: | ---: |
| 512 x 512 | 14.02 | 1.09 | 2.66 |
| 1024 x 1024 | 75.15 | 1.59 | 7.17 |
| 2048 x 2048 | 188.86 | 5.31 | 21.29 |
| 4096 x 4096 | 1095.26 | 27.29 | 114.26 |

The largest frame contains **16,777,216 pixels**. Its measured speedup is
**40.14x GPU-resident**, or **9.59x including transfers**. All four comparisons
had zero mask mismatches and zero measured temperature differences.
Results are hardware/load-dependent, not guaranteed performance.

Both timings include median estimation, filtering, and classification.
CUDA events measure GPU-resident work. Synchronized wall time measures GPU
uploads, computation, and downloading all output arrays. The CPU reference uses
NumPy, not slow Python pixel loops. Timings exclude compilation, warm-up,
allocation, input generation, validation, disk I/O, and plotting; they are
**processing benchmarks, not full CLI latency**.

The separately measured 1024 x 1024 demo detected 55,466 pixels, with synthetic
precision 99.42%, recall 99.72%, and intersection-over-union 99.14%.
Its CPU timing differs from the benchmark run, illustrating run-to-run variance.
All **11 tests passed**, including GPU edge cases and CLI round trips.

## Limitations and next steps

- Frames must already be aligned and calibrated; no image registration is done.
- Median correction assumes most pixels represent the background. Broad changes
  bias it: the generated +2 C drift was estimated as approximately +2.34 C.
- Smoothing can hide tiny hotspots or shift detection boundaries.
- Demonstration thresholds and synthetic quality scores do not generalize
  automatically to real thermal data.
- There is no geolocation, connected-region tracking, or operational alerting.
- Full-frame arrays and the median workspace consume GPU memory.

Useful extensions are real-data validation, connected-region summaries,
reference-background drift estimation, and tiled streaming.

## Presentation and submission

- [Submission fields and publishing instructions](docs/SUBMISSION.md)
- [Project description](docs/PROJECT_DESCRIPTION.md)
- [Validation evidence](docs/VALIDATION.md)
- [Presentation script and slide content](docs/presentation.json)
- [Narrated presentation video](artifacts/presentation/HeatShift-presentation.mp4)

The video uses offline synthesized narration with real generated outputs and
measurements; it is not a live desktop recording. Rebuild it on Windows with:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-media.txt
powershell -ExecutionPolicy Bypass -File scripts\presentation.ps1
powershell -ExecutionPolicy Bypass -File scripts\package.ps1
```

The packaging script creates `submission/HeatShift-source.zip`,
`submission/HeatShift-proof.zip`, and checksums. It excludes the virtual
environment and the supplied rubric PDF. The public repository is
[Sanchit-100/heatshift-cuda](https://github.com/Sanchit-100/heatshift-cuda).
A reviewer-accessible presentation share URL still requires a separate video upload.

The PDF rubric uses **40% code, 20% evidence, 20% description, 20% presentation**;
the pasted assignment mentions 50% for code. This package addresses both sets of
criteria, but the course determines the official weights.

The assignment requires at least **eight hours** of learner work. This generated
package does not certify those hours. Review, adapt, experiment, and rehearse the
project yourself, following your course's academic-integrity requirements.

## References

- [Official CuPy installation and CUDA component wheels](https://docs.cupy.dev/en/stable/install.html)
- [CuPy RawModule / runtime CUDA compilation](https://docs.cupy.dev/en/stable/reference/generated/cupy.RawModule.html)
- [CUDA Programming Guide](https://docs.nvidia.com/cuda/cuda-c-programming-guide/)
- [Google C++ Style Guide](https://google.github.io/styleguide/cppguide.html)
