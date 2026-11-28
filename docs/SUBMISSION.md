# Submission fields

## Project title

**HeatShift: CUDA-Accelerated Thermal Change Screening**

## Code repository URL

**https://github.com/Sanchit-100/heatshift-cuda**

Use this repository's main-page URL, not its `.git` URL, a local path, or the ZIP
download in the course submission field.

The source archive is `submission/HeatShift-source.zip`. Extract it and add the
`data/` and `artifacts/` folders from `submission/HeatShift-proof.zip` to retain
the authentic evidence in the public repository. Do not upload `.venv`, caches,
the original rubric PDF, or redundant submission ZIP files.

### Publish with Git

The working project's `origin` points to `Sanchit-100/heatshift-cuda`. The previous
`Sanchit-100/heatshift` remote is retained as `previous-origin`; its published
history was not overwritten. To push future committed changes from this workspace:

```powershell
git push origin main
```

For a fresh extraction into a new folder, initialize Git and set the author's
GitHub identity before committing. The no-reply email associates the author with
`Sanchit-100` without publishing a personal email:

```powershell
git init -b main
git config user.name "Sanchit Maini"
git config user.email "141770981+Sanchit-100@users.noreply.github.com"
git add .gitignore README.md LICENSE Makefile requirements.txt requirements-media.txt heatshift.py processing.py kernels.cu scripts tests docs data artifacts
git commit -m "Add HeatShift CUDA capstone and verified execution evidence"
git remote add origin https://github.com/Sanchit-100/heatshift-cuda.git
```

Push that fresh history only to an empty repository. If the remote already
contains this project, clone it instead of creating or force-pushing unrelated
history:

```powershell
git clone https://github.com/Sanchit-100/heatshift-cuda.git
```

The commit's author is Sanchit Maini (`Sanchit-100`), with no co-author trailer.
After committing changes in the clone:

```powershell
git push -u origin main
```

Use your normal Git authentication. No credentials are included in this project.
Alternatively upload the extracted files using GitHub's web interface. Open the
repository in a signed-out browser to confirm reviewers can download it.

## Proof of execution upload

Upload **`submission/HeatShift-proof.zip`**. It contains:

- The exact saved synthetic input pair and reference mask.
- Before/after images, the detected mask, and the comparison panel.
- Numerical GPU output, hotspot coordinates CSV, and execution metrics.
- Logs showing 11 passed tests and one invocation processing four frame pairs.
- Hardware/driver output, environment versions, CSV/JSON benchmark, and chart.
- A narrated presentation and video-validation manifest.

Both submission ZIP files have SHA-256 hashes in `submission/checksums.json`.

## Code project description

Use the text in [PROJECT_DESCRIPTION.md](PROJECT_DESCRIPTION.md), adapted to your
own goals and the experiments you actually perform. It explains the application,
GPU kernels, measured results, challenges, and limitations.

## Project presentation/demonstration URL

**Pending video upload.** Upload
`artifacts/presentation/HeatShift-presentation.mp4` to YouTube, Drive, Box, or
another reviewer-accessible location. Paste the actual share URL into the course
field and verify it works without your account. The video meets the 5-10 minute
duration requirement at **9 minutes 17.65 seconds**; the exact measured duration is in
`artifacts/presentation/video-manifest.json`.

This is an evidence-based slide presentation with offline synthesized narration,
not a live screen recording. Replace it with your own narration or record a live
CLI walkthrough if your course expects personal presentation. The editable
content is in [presentation.json](presentation.json), and
`scripts/presentation.ps1` regenerates the video from the saved artifacts.

## Before submission

- Complete the course's minimum eight hours of your own engagement; this package
  does not claim those hours occurred.
- Understand the kernels and be able to explain their synchronization.
- Rerun the tests and a benchmark after any changes; preserve updated evidence.
- Keep the public repository and presentation accessible through peer review.
- Confirm your course's policy on AI assistance and disclose it where required.
- Do not represent synthetic data or synthetic narration as real thermal imagery
  or a live recording.
- Do not claim full command latency is equal to the processing benchmark.
- Verify both submitted URLs are accessible to reviewers.
