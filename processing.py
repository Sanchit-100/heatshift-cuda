from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import cupy as cp
import numpy as np


@dataclass(frozen=True)
class Settings:
    radius: int = 3
    min_rise: float = 6.0
    min_temperature: float = 40.0

    def __post_init__(self):
        if not isinstance(self.radius, int) or not 0 <= self.radius <= 8:
            raise ValueError("radius must be an integer between 0 and 8")
        if not np.isfinite(self.min_rise) or self.min_rise <= 0:
            raise ValueError("min-rise must be finite and positive")
        if not np.isfinite(self.min_temperature):
            raise ValueError("min-temperature must be finite")


def validate_frames(before, after):
    if before.ndim != 2 or before.shape != after.shape or not before.size:
        raise ValueError("frames must be nonempty 2D arrays with identical shapes")
    if before.size > np.iinfo(np.int32).max:
        raise ValueError("frames exceed the CUDA kernel's 32-bit indexing limit")
    if before.dtype.kind not in "fiu" or after.dtype.kind not in "fiu":
        raise ValueError("frames must contain real numeric temperatures")
    if not np.isfinite(before).all() or not np.isfinite(after).all():
        raise ValueError("frames must contain only finite Celsius temperatures")
    limit = np.finfo(np.float32).max / 32
    if np.max(np.abs(before.astype(np.float64))) > limit or np.max(
        np.abs(after.astype(np.float64))
    ) > limit:
        raise ValueError("temperatures exceed safe float32 filter accumulation limits")
    return (
        np.ascontiguousarray(before, dtype=np.float32),
        np.ascontiguousarray(after, dtype=np.float32),
    )


def generate_scene(width, height, seed=42):
    if min(width, height) < 16:
        raise ValueError("synthetic scenes must be at least 16 x 16")
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[:height, :width].astype(np.float32)
    x /= width
    y /= height
    terrain = 25 + 3 * np.sin(8 * x) + 2 * np.cos(7 * y)
    industrial = (x > 0.68) & (x < 0.9) & (y > 0.12) & (y < 0.3)
    terrain[industrial] += 24
    heat = np.zeros((height, width), dtype=np.float32)
    for cx, cy, spread, amplitude in (
        (0.25, 0.32, 0.045, 44),
        (0.58, 0.68, 0.065, 38),
        (0.84, 0.82, 0.035, 48),
    ):
        distance = (x - cx) ** 2 + (y - cy) ** 2
        heat += amplitude * np.exp(-distance / (2 * spread**2))
    before = terrain + rng.normal(0, 0.8, terrain.shape).astype(np.float32)
    after = terrain + 2.0 + heat
    after += rng.normal(0, 0.8, terrain.shape).astype(np.float32)
    spikes = rng.random(terrain.shape) < 0.0005
    after[spikes] += 60
    truth = ((heat >= 6) & (terrain + 2 + heat >= 40)).astype(np.uint8)
    return before.astype(np.float32), after.astype(np.float32), truth


def box_filter(frame, radius):
    result = frame
    for axis in (1, 0):
        padding = [(0, 0), (0, 0)]
        padding[axis] = (radius, radius)
        padded = np.pad(result, padding, mode="edge")
        summed = np.zeros_like(frame)
        for offset in range(2 * radius + 1):
            section = [slice(None), slice(None)]
            section[axis] = slice(offset, offset + frame.shape[axis])
            summed += padded[tuple(section)]
        result = summed / np.float32(2 * radius + 1)
    return result


def process_cpu(before, after, settings):
    drift = np.float32(np.median(after - before))
    smooth_before = box_filter(before, settings.radius)
    smooth_after = box_filter(after, settings.radius)
    change = smooth_after - smooth_before - drift
    mask = (
        (change >= settings.min_rise)
        & (smooth_after >= settings.min_temperature)
    ).astype(np.uint8)
    return smooth_after, change, mask, float(drift)


class GpuPipeline:
    def __init__(self, shape, settings):
        height, width = shape
        self.shape = shape
        self.settings = settings
        self.grid = ((width + 15) // 16, (height + 15) // 16)
        self.block = (16, 16)
        self.shared_bytes = 2 * 16 * (16 + 2 * settings.radius) * 4
        self.before = cp.empty(shape, dtype=cp.float32)
        self.after = cp.empty_like(self.before)
        self.horizontal_before = cp.empty_like(self.before)
        self.horizontal_after = cp.empty_like(self.before)
        self.smooth_before = cp.empty_like(self.before)
        self.smooth_after = cp.empty_like(self.before)
        self.change = cp.empty_like(self.before)
        self.mask = cp.empty(shape, dtype=cp.uint8)
        source = Path(__file__).with_name("kernels.cu").read_text(encoding="utf-8")
        names = ("SmoothHorizontal", "SmoothVertical", "DetectHotspots")
        module = cp.RawModule(
            code=source, options=("--std=c++11",), name_expressions=names
        )
        self.horizontal, self.vertical, self.detect = (
            module.get_function(name) for name in names
        )

    def upload(self, before, after):
        if before.shape != self.shape or after.shape != self.shape:
            raise ValueError("input shapes do not match the allocated GPU pipeline")
        self.before.set(before)
        self.after.set(after)

    def execute(self):
        height, width = self.shape
        dimensions = (
            np.int32(width),
            np.int32(height),
            np.int32(self.settings.radius),
        )
        self.drift = cp.median(self.after - self.before).reshape(1)
        self.horizontal(
            self.grid,
            self.block,
            (
                self.before, self.after,
                self.horizontal_before, self.horizontal_after, *dimensions,
            ),
            shared_mem=self.shared_bytes,
        )
        self.vertical(
            self.grid,
            self.block,
            (
                self.horizontal_before, self.horizontal_after,
                self.smooth_before, self.smooth_after, *dimensions,
            ),
            shared_mem=self.shared_bytes,
        )
        self.detect(
            self.grid,
            self.block,
            (
                self.smooth_before, self.smooth_after, self.drift,
                self.change, self.mask, np.int32(width), np.int32(height),
                np.float32(self.settings.min_rise),
                np.float32(self.settings.min_temperature),
            ),
        )

    def download(self):
        return (
            self.smooth_after.get(), self.change.get(),
            self.mask.get(), float(self.drift.get()[0]),
        )


def device_info():
    device = cp.cuda.Device()
    properties = cp.cuda.runtime.getDeviceProperties(device.id)
    return {
        "gpu": properties["name"].decode(),
        "device_id": device.id,
        "compute_capability": device.compute_capability,
        "gpu_memory_bytes": properties["totalGlobalMem"],
        "cuda_runtime": cp.cuda.runtime.runtimeGetVersion(),
        "cuda_driver": cp.cuda.runtime.driverGetVersion(),
        "cupy": cp.__version__,
        "numpy": np.__version__,
    }


def evaluate(before, after, settings, repeats=5):
    before, after = validate_frames(before, after)
    if repeats < 1:
        raise ValueError("repeats must be positive")
    pipeline = GpuPipeline(before.shape, settings)
    pipeline.upload(before, after)
    pipeline.execute()
    cp.cuda.get_current_stream().synchronize()
    cpu_times, gpu_times, transfer_times = [], [], []
    start, end = cp.cuda.Event(), cp.cuda.Event()
    for _ in range(repeats):
        begin = perf_counter()
        cpu_result = process_cpu(before, after, settings)
        cpu_times.append((perf_counter() - begin) * 1000)
        start.record()
        pipeline.execute()
        end.record()
        end.synchronize()
        gpu_times.append(cp.cuda.get_elapsed_time(start, end))
        begin = perf_counter()
        pipeline.upload(before, after)
        pipeline.execute()
        gpu_result = pipeline.download()
        transfer_times.append((perf_counter() - begin) * 1000)
    smooth_error = float(np.max(np.abs(cpu_result[0] - gpu_result[0])))
    change_error = float(np.max(np.abs(cpu_result[1] - gpu_result[1])))
    mismatches = int(np.count_nonzero(cpu_result[2] != gpu_result[2]))
    if smooth_error > 1e-4 or change_error > 1e-4 or mismatches:
        raise RuntimeError(
            f"CPU/GPU validation failed: smooth error={smooth_error}, "
            f"change error={change_error}, mask mismatches={mismatches}"
        )
    cpu_ms = float(np.median(cpu_times))
    gpu_ms = float(np.median(gpu_times))
    transfer_ms = float(np.median(transfer_times))
    metrics = {
        "height": before.shape[0], "width": before.shape[1],
        "pixels": before.size, "repeats": repeats,
        "radius": settings.radius, "min_rise_c": settings.min_rise,
        "min_temperature_c": settings.min_temperature,
        "ambient_drift_c": gpu_result[3],
        "hotspot_pixels": int(gpu_result[2].sum()),
        "cpu_ms": cpu_ms, "gpu_resident_ms": gpu_ms,
        "gpu_with_transfers_ms": transfer_ms,
        "resident_speedup": cpu_ms / gpu_ms,
        "transfer_speedup": cpu_ms / transfer_ms,
        "smooth_max_error_c": smooth_error,
        "change_max_error_c": change_error,
        "mask_mismatches": mismatches,
        "validation": "PASS",
    }
    return gpu_result, metrics


def detection_quality(mask, truth):
    if truth.shape != mask.shape or not np.isin(truth, (0, 1)).all():
        raise ValueError("truth must be a binary array matching the frames")
    predicted, actual = mask.astype(bool), truth.astype(bool)
    true_positive = int(np.count_nonzero(predicted & actual))
    false_positive = int(np.count_nonzero(predicted & ~actual))
    false_negative = int(np.count_nonzero(~predicted & actual))
    union = true_positive + false_positive + false_negative
    return {
        "true_positive": true_positive, "false_positive": false_positive,
        "false_negative": false_negative,
        "precision": true_positive / max(1, true_positive + false_positive),
        "recall": true_positive / max(1, true_positive + false_negative),
        "intersection_over_union": true_positive / union if union else 1.0,
    }
