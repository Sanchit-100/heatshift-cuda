PYTHON ?= python
ifeq ($(OS),Windows_NT)
SHELL := cmd.exe
.SHELLFLAGS := /C
endif

.PHONY: setup build test demo benchmark

setup:
	"$(PYTHON)" -m pip install -r requirements.txt

build:
	"$(PYTHON)" heatshift.py info
	"$(PYTHON)" -c "from processing import GpuPipeline, Settings; GpuPipeline((16, 16), Settings()); print('CUDA kernels compiled with NVRTC')"

test:
	"$(PYTHON)" -m unittest discover -s tests -v

demo:
	"$(PYTHON)" heatshift.py generate --output data/scene.npz
	"$(PYTHON)" heatshift.py run --input data/scene.npz --output artifacts/demo

benchmark:
	"$(PYTHON)" heatshift.py benchmark --sizes 512 1024 2048 4096
