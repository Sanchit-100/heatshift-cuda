# Validation report

Verified on Windows 11, Python 3.13.2, CuPy 14.2.0, CUDA runtime 12.9,
NVIDIA driver 592.82, and a GTX 1650 with 4 GB VRAM.

## Testing strategy

This is a standalone GPU CLI, not a web service. There is no database, network
API, authentication system, or browser application to mock or deploy. Docker
was unavailable; Node 22.14.0 was available. Neither is required for its runtime.
No infrastructure or browser-test fallback was used.

Critical journeys:

1. Generate aligned input arrays, persist them, process them on CUDA, and reload
   numerical output with verified dimensions and detections.
2. Reject malformed inputs without producing success-shaped output artifacts.
3. Process multiple frame pairs in one command and persist separate validated
   benchmark records.
4. Compare actual GPU results against the CPU reference across tiny and partial
   tiles, maximal halos, and threshold boundaries.
5. Detect new heat while rejecting uniform warming and isolated spikes.

Tests use temporary directories for CLI persistence checks and deterministic
data for numerical comparisons. GPU availability is mandatory: device failures
fail the suite rather than silently skipping GPU tests.

## Executed checks

| Check | Result | Exit code | Evidence |
| --- | --- | ---: | --- |
| CLI GPU startup | PASS | 0 | `artifacts/full-run.log` |
| Python syntax compilation | PASS | 0 | Executed before the full run |
| Unit/GPU/CLI tests | 11 passed, 0 failed, 0 skipped | 0 | `artifacts/full-run.log` |
| Input generation and demo | PASS | 0 | `data/scene.npz`, `artifacts/demo/` |
| Four-size benchmark | PASS | 0 | `artifacts/benchmark/benchmark.json` |
| Dependency consistency | PASS | 0 | `python -m pip check` |
| Makefile build and NVRTC compilation | PASS | 0 | Verified with MinGW Make |
| Narrated presentation | PASS | 0 | `artifacts/presentation/video-manifest.json` |
| Extracted source archive tests | 11 passed, 0 failed, 0 skipped | 0 | Ran from a separate temporary directory |

The complete command was:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\run.ps1 -Repeats 7
```

The saved benchmark covers 512, 1024, 2048, and 4096 square frames in one
invocation, not four manually assembled runs. Each record contains seven timing
repetitions, zero mask mismatches, and zero measured maximum output difference.
CPU/GPU validation requires absolute temperature error at most 0.0001 C and
exactly equal masks.

Resident measurements use CUDA events with explicit completion synchronization.
Transfer-inclusive measurements use wall time from upload through downloading
all outputs. Both exclude JIT compilation, warm-up, allocation, generation,
validation, and output I/O. The input array validation is also outside timing.

The presentation encoder checks that narration lasts 300-600 seconds and that
the final MP4 fully decodes with both video and audio streams. Its own manifest
records those results. The encoded video duration is 557.65 seconds at 1280 x 720.
It uses authentic saved outputs with synthesized speech. Both ZIP archives
passed integrity checks and matched their recorded SHA-256 hashes.

## Observed limitations

CuPy emitted a CUDA-path warning because CUDA component wheels were used without
a system toolkit. GPU discovery, NVRTC compilation, tests, and large processing
all succeeded. The initial PowerShell wrapper interpreted native stderr as a
terminating error; it was corrected to check native process exit codes while
still surfacing stderr.

Only this Windows/NVIDIA environment was executed. Linux instructions and
different hardware configurations remain unverified. No real-world thermal
dataset, operational warning accuracy, or eight-hour learner effort is claimed.

**Overall: PASS for the local GPU application and saved execution evidence.**
The public repository is https://github.com/Sanchit-100/heatshift-cuda.
A reviewer-accessible presentation share URL still requires a separate upload.
