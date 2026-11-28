# Project description

HeatShift is a GPU-accelerated thermal-change screening application that compares
two aligned temperature images and highlights newly emerging heat regions. Its
motivation is to demonstrate a practical CUDA workflow in which existing warm
infrastructure, scene-wide ambient warming, and isolated sensor spikes should
not all be treated as new events. A deterministic synthetic scene provides known
hotspots and a clean reference mask without requiring externally licensed data.

Python manages the command-line interface, file formats, plots, and validation.
The image-processing work runs on an NVIDIA GPU: CuPy computes the median frame
difference, and three custom CUDA C++ kernels perform horizontal smoothing,
vertical smoothing, and hotspot classification. The filters use shared-memory
tiles and a separable neighborhood operation. Detection requires both a
configurable corrected temperature rise and a minimum current temperature.

An independent NumPy reference checks every output pixel. The verified test
suite covers ambient warming, stable heat sources, noise suppression, image
edges, partial CUDA blocks, maximum filter radius, threshold boundaries,
malformed input, and persisted CLI outputs. Eleven tests passed without GPU
skips. A single benchmark invocation processed four frame-pair sizes, up to
4096 x 4096 pixels, with seven repetitions per size and zero CPU/GPU mismatches.

On the tested GTX 1650, the largest pair took 1095.26 ms on the CPU, 27.29 ms with
GPU-resident data, and 114.26 ms when GPU transfers were included. The distinction
between resident and transfer-inclusive measurements is a central lesson: data
movement substantially reduces the apparent acceleration. Compilation, warm-up,
allocation, plotting, and file I/O are excluded from these processing timings.
The saved 1024 x 1024 synthetic demo achieved 99.14% intersection-over-union with
the clean reference mask.

The most important implementation challenges were synchronizing shared-memory
tiles safely at image boundaries, matching CPU and GPU numerical behavior, and
measuring asynchronous CUDA execution correctly. A Windows execution-script
issue also showed why native stderr warnings must not be confused with nonzero
process exit codes. The final scripts explicitly check exit codes.

The results also expose methodological limitations. Median drift estimation was
approximately 2.34 C despite a generated 2 C ambient increase, because the new
heat distribution shifts the median. Smoothing can erase small hotspots, and
synthetic scores do not demonstrate operational fire-detection accuracy. Future
work should evaluate real calibrated thermal observations, group adjacent
hotspot pixels into regions, and stream large rasters through bounded GPU memory.
HeatShift is an educational screening prototype, not an emergency warning system.

Adapt this description to your actual motivation and experiments before
submitting it. The supplied package is not a record of eight hours of learner
engagement, and any assistance should be disclosed as your course requires.
