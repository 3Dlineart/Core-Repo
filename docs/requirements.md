# Requirements

Requirements marked **verified** were measured on the development and test
machines (Windows 11, RTX 4060 Ti 16 GB and RTX 5070 12 GB, 16 GB RAM).
Others are labelled as estimates.

## Operating system

- **Windows 10 or Windows 11, 64-bit** (verified on Windows 11).
- The Python code in `core/` is portable, but the installer, shortcuts and
  the `start.bat` script are Windows-specific. Linux and macOS are not tested.

## Hardware

| | Hybrid (default) | AI illustration (optional) |
|---|---|---|
| CPU | Any modern x64 CPU (verified) | Any modern x64 CPU |
| GPU | Optional: works on CPU (estimate: 1-3 min per photo) | NVIDIA GPU with CUDA, **12 GB VRAM verified**; 8 GB is the documented minimum for 4-bit |
| RAM | 8 GB (verified with 16 GB) | 16 GB minimum (verified) |
| Disk | ~2 GB for packages and models | ~20 GB extra for the FLUX.2 [klein] 4B model (15.9 GB) plus PyTorch (~3-4 GB, estimate per wheel) |
| Time per photo | 7-24 s with SAM on GPU (measured) | 25-36 s per photo, plus ~20 s model load (measured) |

There is no cloud fallback: when the GPU or VRAM is insufficient, the AI
engine reports it clearly and suggests 768 px, 4-bit precision or the other
engines.

## Software

- Python 3.12 or newer for running from source (3.14 tested).
- Packages in [`requirements.txt`](../requirements.txt): PySide6-Essentials,
  opencv-python, numpy, scipy, networkx, shapely, trimesh, manifold3d,
  mapbox-earcut, pillow, torch 2.10 (CUDA 13.0 build; standard build works),
  diffusers, transformers, accelerate, safetensors, bitsandbytes,
  huggingface_hub, hf_xet, segment-anything-py, scikit-image, pytest.
- The setup EXE downloads all of these; you do not install them by hand.

## Models and network

- Internet is needed only for downloads: packages during setup, and the
  models (SAM 358 MB, SegFormer ~15 MB, optional FLUX.2 [klein] 4B 15.9 GB).
- After that, LineForge runs fully offline. No account, API key or
  subscription is used.
- The AI model is downloaded from Hugging Face and must be fetched from there
  at least once; it is not bundled in the installer.

## Supported formats

| Direction | Formats |
|---|---|
| Input photographs | JPG, JPEG, PNG, WEBP, BMP, TIF, TIFF |
| Projects | `.lforge` (JSON with embedded original) |
| Export | SVG (vector), STL (binary, millimetres), PNG (project preview) |

## Tested printer

Bambu Lab P1S with a 0.4 mm nozzle. A 100 mm wide model (87 mm high) sliced
and produced G-code with the bundled Bambu Studio CLI. Other FDM printers
work with the exported STL.
