import argparse
import csv
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

import cupy as cp
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from processing import (
    Settings, detection_quality, device_info, evaluate,
    generate_scene, validate_frames,
)


def positive_integer(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def save_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def load_frames(path):
    with np.load(path, allow_pickle=False) as data:
        if "before" not in data or "after" not in data:
            raise ValueError("input NPZ must include 'before' and 'after'")
        before, after = validate_frames(data["before"], data["after"])
        truth = data["truth"] if "truth" in data else None
    if truth is not None:
        detection_quality(np.zeros(before.shape, dtype=np.uint8), truth)
    return before, after, truth


def save_images(output, before, after, result, truth):
    smooth, change, mask, _ = result
    low, high = min(before.min(), after.min()), max(before.max(), after.max())
    plt.imsave(output / "01_before.png", before, cmap="inferno", vmin=low, vmax=high)
    plt.imsave(output / "02_after.png", after, cmap="inferno", vmin=low, vmax=high)
    plt.imsave(output / "03_hotspots.png", mask, cmap="gray", vmin=0, vmax=1)
    panels = [
        (before, "Before: stable hot infrastructure", "inferno", low, high),
        (after, "After: emerging heat + sensor noise", "inferno", low, high),
        (smooth, "CUDA shared-memory smoothing", "inferno", low, high),
        (change, "Rise after ambient correction (C)", "coolwarm", -10, 45),
        (mask, "Detected emerging hotspots", "gray", 0, 1),
        (truth if truth is not None else after,
         "Synthetic ground truth" if truth is not None else "Detection overlay",
         "gray" if truth is not None else "inferno",
         0 if truth is not None else low, 1 if truth is not None else high),
    ]
    figure, axes = plt.subplots(2, 3, figsize=(15, 8), layout="constrained")
    for axis, (image, title, cmap, vmin, vmax) in zip(axes.flat, panels):
        artist = axis.imshow(image, cmap=cmap, vmin=vmin, vmax=vmax)
        axis.set_title(title)
        axis.set_axis_off()
        if cmap not in ("gray",):
            figure.colorbar(artist, ax=axis, shrink=0.75, label="Celsius")
    figure.suptitle("HeatShift | CUDA thermal-change screening", fontsize=19)
    figure.savefig(output / "comparison.png", dpi=130)
    plt.close(figure)


def run_analysis(args):
    before, after, truth = load_frames(args.input)
    settings = Settings(args.radius, args.min_rise, args.min_temperature)
    result, metrics = evaluate(before, after, settings, args.repeats)
    metadata = {
        **metrics, **device_info(),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "utc_time": datetime.now(timezone.utc).isoformat(),
        "input": args.input.name,
        "command": ["heatshift.py", *sys.argv[1:]],
    }
    if truth is not None:
        metadata["synthetic_quality"] = detection_quality(result[2], truth)
    args.output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output / "result.npz",
        smoothed_after=result[0], corrected_change=result[1], mask=result[2],
    )
    save_json(args.output / "metrics.json", metadata)
    with (args.output / "hotspots.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(("row", "column", "temperature_c", "corrected_rise_c"))
        for row, column in zip(*np.nonzero(result[2])):
            writer.writerow(
                (row, column, f"{result[0][row, column]:.4f}",
                 f"{result[1][row, column]:.4f}")
            )
    save_images(args.output, before, after, result, truth)
    text = json.dumps(metadata, indent=2, allow_nan=False)
    (args.output / "execution.log").write_text(text + "\n", encoding="utf-8")
    print(text)


def run_benchmark(args):
    settings = Settings(args.radius, args.min_rise, args.min_temperature)
    args.output.mkdir(parents=True, exist_ok=True)
    rows = []
    for size in args.sizes:
        before, after, _ = generate_scene(size, size, args.seed)
        _, metrics = evaluate(before, after, settings, args.repeats)
        rows.append(metrics)
        print(
            f"{size}x{size}: CPU {metrics['cpu_ms']:.2f} ms | "
            f"GPU {metrics['gpu_resident_ms']:.2f} ms | "
            f"with transfers {metrics['gpu_with_transfers_ms']:.2f} ms | "
            f"mask mismatches {metrics['mask_mismatches']}",
            flush=True,
        )
        cp.get_default_memory_pool().free_all_blocks()
    with (args.output / "benchmark.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    save_json(args.output / "benchmark.json", {
        "hardware": device_info(),
        "utc_time": datetime.now(timezone.utc).isoformat(),
        "seed": args.seed, "results": rows,
        "timing_scope": {
            "cpu": "NumPy median + two separable box filters + classification",
            "gpu_resident": "CUDA events: GPU median + all three custom kernels",
            "gpu_with_transfers": "wall clock: upload + processing + all outputs downloaded",
            "excluded": "JIT/warm-up, input generation, allocation, validation, file/plot I/O",
            "statistic": "median of repeated measurements; single CUDA stream",
        },
    })
    figure, axis = plt.subplots(figsize=(9, 5), layout="constrained")
    sizes = [row["pixels"] / 1e6 for row in rows]
    for key, label in (
        ("cpu_ms", "CPU NumPy"),
        ("gpu_resident_ms", "CUDA, GPU-resident"),
        ("gpu_with_transfers_ms", "CUDA, including transfers"),
    ):
        axis.plot(sizes, [row[key] for row in rows], "o-", label=label)
    axis.set(xlabel="Frame size (megapixels)", ylabel="Median time (ms)",
             title="HeatShift: measured pipeline latency")
    axis.legend()
    axis.grid(alpha=0.25)
    figure.savefig(args.output / "benchmark.png", dpi=150)
    plt.close(figure)


def build_parser():
    parser = argparse.ArgumentParser(
        description="HeatShift: real CUDA thermal-change screening; no CPU fallback."
    )
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("info", help="verify CUDA availability and print GPU metadata")
    generate = commands.add_parser("generate", help="create reproducible thermal frames")
    generate.add_argument("--width", type=positive_integer, default=1024)
    generate.add_argument("--height", type=positive_integer, default=1024)
    generate.add_argument("--seed", type=int, default=42)
    generate.add_argument("--output", type=Path, default=Path("data/scene.npz"))
    run = commands.add_parser("run", help="process NPZ frames, validate CPU/GPU, export evidence")
    run.add_argument("--input", type=Path, required=True)
    run.add_argument("--output", type=Path, default=Path("artifacts/demo"))
    benchmark = commands.add_parser("benchmark", help="process multiple large frame pairs")
    benchmark.add_argument("--sizes", type=positive_integer, nargs="+", default=[512, 1024, 2048, 4096])
    benchmark.add_argument("--seed", type=int, default=42)
    benchmark.add_argument("--output", type=Path, default=Path("artifacts/benchmark"))
    for command in (run, benchmark):
        command.add_argument("--radius", type=int, default=3)
        command.add_argument("--min-rise", type=float, default=6.0)
        command.add_argument("--min-temperature", type=float, default=40.0)
        command.add_argument("--repeats", type=positive_integer, default=5)
    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()
    try:
        if args.command == "info":
            print(json.dumps(device_info(), indent=2))
        elif args.command == "generate":
            before, after, truth = generate_scene(args.width, args.height, args.seed)
            args.output.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(args.output, before=before, after=after, truth=truth)
            print(f"Saved {args.width} x {args.height} synthetic frames to {args.output}")
        elif args.command == "run":
            run_analysis(args)
        else:
            run_benchmark(args)
    except (ValueError, OSError, RuntimeError, cp.cuda.runtime.CUDARuntimeError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
