import argparse
import json
import subprocess
import textwrap
import wave
from pathlib import Path

import imageio_ffmpeg
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "artifacts" / "presentation"


def render_slides():
    demo = json.loads((ROOT / "artifacts/demo/metrics.json").read_text())
    benchmark = json.loads((ROOT / "artifacts/benchmark/benchmark.json").read_text())
    largest = max(benchmark["results"], key=lambda row: row["pixels"])
    values = {
        "gpu": demo["gpu"], "hotspot_pixels": f"{demo['hotspot_pixels']:,}",
        "precision": f"{demo['synthetic_quality']['precision']:.2%}",
        "recall": f"{demo['synthetic_quality']['recall']:.2%}",
        "iou": f"{demo['synthetic_quality']['intersection_over_union']:.2%}",
        "cpu_ms": f"{largest['cpu_ms']:.2f}",
        "gpu_ms": f"{largest['gpu_resident_ms']:.2f}",
        "transfer_ms": f"{largest['gpu_with_transfers_ms']:.2f}",
        "resident_speedup": f"{largest['resident_speedup']:.2f}",
        "transfer_speedup": f"{largest['transfer_speedup']:.2f}",
    }
    chapters = json.loads((ROOT / "docs/presentation.json").read_text())
    OUTPUT.mkdir(parents=True, exist_ok=True)
    for number, chapter in enumerate(chapters, 1):
        for field in ("title", "subtitle", "narration"):
            chapter[field] = chapter[field].format(**values)
        chapter["bullets"] = [bullet.format(**values) for bullet in chapter["bullets"]]
        figure = plt.figure(figsize=(12.8, 7.2), dpi=100, facecolor="#101827")
        figure.text(0.055, 0.9, chapter["title"], fontsize=30, color="white", weight="bold")
        figure.text(0.055, 0.825, chapter["subtitle"], fontsize=15, color="#52d6bd")
        image = chapter.get("image")
        width = 46 if image else 88
        y = 0.71
        for bullet in chapter["bullets"]:
            wrapped = textwrap.fill(bullet, width=width)
            figure.text(0.06, y, "- " + wrapped, fontsize=16, color="#e6ecf5",
                        va="top", linespacing=1.4)
            y -= 0.065 * (wrapped.count("\n") + 1) + 0.06
        if image:
            axis = figure.add_axes((0.55, 0.16, 0.42, 0.6))
            axis.imshow(plt.imread(ROOT / image))
            axis.set_axis_off()
        figure.text(0.055, 0.055, "HEATSHIFT  |  CUDA CAPSTONE  |  AUTHENTIC EXECUTION RESULTS",
                    fontsize=10, color="#9aa9be")
        figure.text(0.91, 0.055, f"{number:02d} / {len(chapters):02d}",
                    fontsize=10, color="#9aa9be")
        figure.savefig(OUTPUT / f"slide-{number:02d}.png", facecolor=figure.get_facecolor())
        plt.close(figure)
    (OUTPUT / "chapters.json").write_text(json.dumps(chapters, indent=2) + "\n")
    print(f"Rendered {len(chapters)} slides; narration contains "
          f"{sum(len(chapter['narration'].split()) for chapter in chapters)} words.")


def encode_video():
    chapters = json.loads((OUTPUT / "chapters.json").read_text())
    encoder = imageio_ffmpeg.get_ffmpeg_exe()
    duration = 0
    segments = []
    for number in range(1, len(chapters) + 1):
        audio = OUTPUT / f"audio-{number:02d}.wav"
        with wave.open(str(audio)) as recording:
            duration += recording.getnframes() / recording.getframerate()
        segment = OUTPUT / f"segment-{number:02d}.mp4"
        subprocess.run([
            encoder, "-hide_banner", "-loglevel", "error", "-y",
            "-loop", "1", "-framerate", "15", "-i", str(OUTPUT / f"slide-{number:02d}.png"),
            "-i", str(audio), "-c:v", "libx264", "-preset", "ultrafast",
            "-tune", "stillimage", "-pix_fmt", "yuv420p", "-c:a", "aac",
            "-b:a", "128k", "-shortest", str(segment),
        ], check=True)
        segments.append(segment)
    if not 300 <= duration <= 600:
        raise ValueError(f"Presentation narration is {duration:.1f}s; required duration is 300-600s")
    playlist = OUTPUT / "segments.txt"
    playlist.write_text("\n".join(f"file '{segment.name}'" for segment in segments) + "\n")
    video = OUTPUT / "HeatShift-presentation.mp4"
    subprocess.run([
        encoder, "-hide_banner", "-loglevel", "error", "-y",
        "-f", "concat", "-safe", "0", "-i", str(playlist),
        "-c", "copy", "-movflags", "+faststart", str(video),
    ], check=True)
    subprocess.run([
        encoder, "-hide_banner", "-loglevel", "error", "-i", str(video),
        "-map", "0:v:0", "-map", "0:a:0", "-f", "null", "-",
    ], check=True)
    frames = imageio_ffmpeg.read_frames(str(video))
    try:
        video_duration = next(frames)["duration"]
    finally:
        frames.close()
    if not 300 <= video_duration <= 600:
        raise ValueError(f"Encoded presentation is {video_duration}s; required duration is 300-600s")
    manifest = {
        "video": video.name, "narration_duration_seconds": duration,
        "video_duration_seconds": video_duration,
        "slide_count": len(chapters), "resolution": "1280x720",
        "narration": "Offline Windows System.Speech synthesized voice",
        "visuals": "Slides rendered from saved authentic CUDA execution artifacts",
        "live_screen_recording": False,
        "duration_requirement": "PASS", "full_audio_video_decode": "PASS",
    }
    (OUTPUT / "video-manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    for segment in segments:
        segment.unlink()
    for number in range(1, len(chapters) + 1):
        (OUTPUT / f"audio-{number:02d}.wav").unlink()
    playlist.unlink()
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Render the evidence-based capstone presentation.")
    parser.add_argument("mode", choices=("slides", "video"))
    arguments = parser.parse_args()
    if arguments.mode == "slides":
        render_slides()
    else:
        encode_video()
