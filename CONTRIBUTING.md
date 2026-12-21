# Contributing to LineForge

Thanks for your interest in improving LineForge. This guide explains how to
report problems, propose features, set up a development environment, and send
a pull request.

By taking part you agree to follow the [Code of Conduct](CODE_OF_CONDUCT.md).

## Reporting bugs

Open an issue with the **Bug report** template and include:

- What you did, what you expected, and what happened.
- Your Windows version, LineForge version (top bar **About**), GPU and VRAM.
- The log lines from `%APPDATA%\LineForge\lineforge.log`.
- A screenshot or the input image when the problem is visual.

Use the **Installation problem** or **AI generation problem** template when
those fit better. Do not paste personal photographs that you do not want to
share publicly.

Security problems go through [SECURITY.md](SECURITY.md), not a public issue.

## Proposing features

Open an issue with the **Feature request** template and describe the problem
before the solution. Large changes are best discussed first so that the design
fits the architecture:

- `core/` is UI-independent and tested headless.
- `core/local_ai/` holds the three engines (Hybrid, AI illustration, Classic).
- `core/planar_generator.py` turns strokes into the printable flat sculpture.
- `ui/` holds only Qt widgets and wires them to `core/`.

## Development setup

Requirements: Windows 10/11 64-bit and Python 3.12+ (3.14 is tested).

```bat
git clone https://github.com/3Dlineart/Core-Repo.git
cd Core-Repo
python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install torch==2.10.0+cu130 --index-url https://download.pytorch.org/whl/cu130
python -m pip install -r requirements.txt
python tools\fetch_sam.py
python main.py
```

No GPU? Install the CPU wheel of PyTorch instead of the CUDA line. The test
suite runs without a GPU and without model weights.

Optional assets used by the Hybrid engine:

- SAM checkpoint (358 MB): `python tools\fetch_sam.py`
- SegFormer masker: downloaded on first use into `%APPDATA%\LineForge\models`

## Tests

```bat
.venv\Scripts\python.exe -m pytest -q
```

The suite needs no model weights, no GPU, and no network. A test that would
need the FLUX model is not part of CI. Please add a focused test when you change
logic, and make sure the suite passes before you open a pull request.

## Building the installer

```bat
python -m pip install -r requirements.txt
python tools\build_installer.py
```

This produces `dist/LineForge-Setup-x64.exe` (Windows only; PyInstaller cannot
cross-compile).

## Pull requests

1. Fork the repository and create a branch: `git switch -c fix/short-name`.
2. Keep changes focused; do not mix refactoring with behaviour changes.
3. Follow the existing code style: type hints, `from __future__ import
   annotations`, short docstrings, no new dependency without discussion.
4. Run the test suite and report the result in the pull request.
5. Complete the pull request template, including screenshots for UI changes.

Pull requests that add features must not break the existing three engines or
the rule that the 2D preview, SVG and STL share the same geometry.

## Coding standards

- Python 3.12+ syntax, 4-space indentation, about 100 columns per line.
- UI text in short, clear English; keep the existing visual theme in
  `ui/theme.py`.
- Never commit model weights, `*.stl` exports, `debug_*` images, local paths,
  secrets, or a `.venv` folder.
- Third-party models must keep their own licences; add new ones to
  [CREDITS.md](CREDITS.md).
