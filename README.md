<p align="center">
  <img src="docs/images/banner.png" alt="LineForge — turn any photograph into a 3D-printable line sculpture" width="100%">
</p>

<p align="center">
  <a href="https://github.com/3Dlineart/Core-Repo/releases/latest"><img src="https://img.shields.io/github/v/release/3Dlineart/Core-Repo?include_prereleases&style=flat-square&color=F2B25C" alt="Latest release"></a>
  <a href="https://github.com/3Dlineart/Core-Repo/actions/workflows/ci.yml"><img src="https://github.com/3Dlineart/Core-Repo/actions/workflows/ci.yml/badge.svg?branch=main" alt="CI status"></a>
  <a href="LICENSE"><img src="https://img.shields.io/github/license/3Dlineart/Core-Repo?style=flat-square&color=F2B25C" alt="License: Apache-2.0"></a>
  <a href="https://github.com/3Dlineart/Core-Repo/stargazers"><img src="https://img.shields.io/github/stars/3Dlineart/Core-Repo?style=flat-square&color=F2B25C" alt="GitHub stars"></a>
  <a href="https://github.com/3Dlineart/Core-Repo/issues"><img src="https://img.shields.io/github/issues/3Dlineart/Core-Repo?style=flat-square" alt="Open issues"></a>
  <img src="https://img.shields.io/badge/platform-Windows%2010%20%7C%2011-0078D6?style=flat-square&logo=windows&logoColor=white" alt="Windows 10 / 11">
  <img src="https://img.shields.io/badge/python-3.12%2B-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python 3.12+">
  <img src="https://img.shields.io/badge/status-release%20candidate-F2B25C?style=flat-square" alt="Status: release candidate">
</p>

<h1 align="center">LineForge</h1>

<p align="center">
  <b>Turn any photograph into clean line art and a 3D-printable line sculpture.</b><br>
  Free, open source, private and local. No account, no API key, no cloud.
</p>

<p align="center">
  <a href="https://github.com/3Dlineart/Core-Repo/releases/latest"><b>Download for Windows</b></a> ·
  <a href="docs/usage.md">Documentation</a> ·
  <a href="https://github.com/3Dlineart/Core-Repo/issues">Issues</a> ·
  <a href="CHANGELOG.md">Changelog</a>
</p>

---

![From photograph to line art to a 3D print preview](docs/images/showcase.png)

## What is LineForge?

LineForge is a Windows desktop application that turns a photograph into a
clean line drawing and then into a flat, printable 3D model: a **line
sculpture** that stands upright on a small foot. The same geometry is used for
the 2D line view, the SVG export, the slicer-style 3D preview and the STL, so
what you see is what you slice and print.

It is made for people who want a personal, printable memory of a photo (a
portrait, a couple, a pet), for makers with an FDM printer, and for anyone who
wants a real local AI drawing tool without a subscription.

### Why LineForge?

- **Private by design.** Your photos never leave the computer. There is no
  server and no cloud service.
- **Free and open source.** Apache-2.0 code, free local models, no credits.
- **Real printable output.** A watertight 1-body STL in millimetres, checked
  before export, not an image on a plane.
- **A real 3D preview.** The 3D view shows the actual final mesh on a build
  plate, like Bambu Studio, so you can orbit and check it before slicing.
- **Three engines, one pipeline.** Pick the fast photo-derived outline engine,
  the optional local AI illustration engine, or the classic edge engine.

## Features

| Feature | What it does |
|---|---|
| **Three generation engines** | **Hybrid (photo)** is the default: local instance segmentation draws every person and pet, with clean outlines and simple face features. **AI illustration** redraws the photo with local FLUX.2 [klein] 4B. **Classic** is the original edge-based continuous-line engine. |
| **Local AI, no API** | FLUX.2 [klein] 4B runs in-process through Diffusers. No account, API key, subscription or external image service. |
| **Three detail modes** | Minimal, Balanced and Detailed illustration styles. |
| **Erase brush** | Drag over a false line in the 2D line view. The illustration is cleaned locally and traced again. |
| **Flat line sculpture** | Each stroke gets a real width, is joined into one flat plate with a foot, and exported upright. Gaps over 4 mm are dropped; tiny end loops are trimmed. |
| **Slicer-style 3D preview** | Print plate, grid, perspective, depth-sorted filament shading, a real-size card and orbit controls. |
| **STL export with validation** | Binary STL, watertight and single-component check, with real dimensions, triangle count and volume shown before saving. |
| **SVG export** | Clean vector paths in millimetres, matching the STL. |
| **Projects and presets** | `.lforge` projects embed the photo and illustration, so reopening never reruns a model. Five built-in presets plus your own. |
| **Image tools** | Rotate, flip, crop, brightness, contrast, background removal, grayscale analysis. |
| **Modern Windows UI** | Dark, focused interface with live 2D/3D switching, undo/redo and keyboard shortcuts. |

## Screenshots

| Line art (2D) | 3D print preview (real mesh) |
|---|---|
| ![Main application window with line art](docs/images/app-main.png) | ![Slicer-style 3D preview of the final model](docs/images/app-3d.png) |

| STL export review | About dialog |
|---|---|
| ![Export STL dialog with mesh validation](docs/images/app-export.png) | ![About LineForge](docs/images/app-about.png) |

![Generation in progress](docs/images/app-generating.png)

These are real screenshots of LineForge 2.0.0-rc.1 on Windows with a real test
photograph. The AI illustration engine was running when they were taken.

## Real results

![Line sculpture previews from the real test set](docs/images/results.png)

The test set includes a woman with her dog, a dog portrait and a couple.
Each folder under [`tests/real/artistic`](tests/real/artistic) holds the
original photo, the line art, previews and the report. The test photos are
freely licensed images from Wikimedia Commons (see [CREDITS.md](CREDITS.md)).
A 100 mm model (87 mm high) was sliced with Bambu Studio for a Bambu Lab P1S
and printed successfully.

## Download and install

### Windows installer (recommended)

1. Download **[LineForge-Setup-x64.exe](https://github.com/3Dlineart/Core-Repo/releases/latest)**
   from the latest release.
2. Run it and press **Install LineForge**.
3. Setup copies the app, installs Python if needed, installs the packages and
   the local engines, creates Start Menu and Desktop shortcuts and registers a
   clean uninstall entry.
4. Launch LineForge.

The **15.9 GB AI illustration model is optional** and can be unchecked during
setup; the default Hybrid engine and Classic work without it. You can download
it later under **Local AI settings** in the app. Interrupted downloads resume
when you run setup again.

No administrator rights are needed. Uninstall via **Settings > Apps > Installed
apps > LineForge**.

Full details, including the `start.bat` route and manual developer setup:
[docs/installation.md](docs/installation.md).

### Run from source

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

Or simply double-click `start.bat` (it creates the environment on first run).

## Usage in five steps

1. **Import photograph** or drop a JPG, PNG, WEBP, BMP or TIF file.
2. Keep **Hybrid (photo)** for a fast, faithful outline, or switch to **AI
   illustration** or **Classic**.
3. Review **Original / Line / Compare** and open **3D** to orbit the real mesh.
4. Adjust style, width, thickness or use **Erase** on unwanted lines.
5. **Export STL** for printing, **Export SVG** for vector work, or **Save**
   the `.lforge` project.

Shortcuts: `Ctrl+N` new, `Ctrl+O` open, `Ctrl+S` save, `Ctrl+Z`/`Ctrl+Y`
undo/redo, `Ctrl+E` export STL.

More in the [usage guide](docs/usage.md).

## How it works

```
Photograph ──► Engine (Hybrid | AI illustration | Classic)
                  │
                  ▼
          Line art (raster) ──► Vector strokes ──► Flat line sculpture
                                                     │
                       ┌─────────────────────────────┼──────────────────────┐
                       ▼                             ▼                      ▼
                2D Line view                  3D preview (mesh)        SVG + STL
```

- **Hybrid** (default, `core/local_ai/hybrid.py`): SAM gives every person and
  pet its own mask, prompted at YuNet faces and the animal part of the
  SegFormer mask. Each silhouette and its real holes become one smooth
  outline; face features come from YuNet landmarks. No generative model, so
  nothing is invented.
- **AI illustration** (`core/local_ai/engine.py`): local FLUX.2 [klein] 4B
  redraws the photo with a reference line-work plate and a versioned prompt.
  Needs the optional model and an NVIDIA GPU.
- **Classic** (`core/continuous_path.py`): the original edge-based continuous
  line engine; needs no model.
- **Sculpture** (`core/planar_generator.py`): semantic simplification, real
  stroke width, connectors up to 4 mm, rail and standing foot, flat extrusion,
  watertight validation.
- **Preview = export**: `ModelResult.preview_parts` drives the 2D view,
  `model.mesh` drives the 3D view and STL, `export_svg` uses the same paths.

Architecture and design notes: see the [project structure](#project-structure)
below and [docs/usage.md](docs/usage.md).

## Requirements

| | Hybrid (default) | AI illustration (optional) |
|---|---|---|
| OS | Windows 10/11 64-bit | Windows 10/11 64-bit |
| CPU | Any modern x64 CPU | Any modern x64 CPU |
| GPU | Optional (CPU works, slower) | NVIDIA GPU, 12 GB VRAM verified, 8 GB minimum for 4-bit |
| RAM | 8 GB | 16 GB |
| Disk | ~2 GB (packages + engines) | ~20 GB extra for the model and PyTorch |
| Speed | 7–24 s per photo (GPU); 1–3 min on CPU (estimate) | 25–36 s per photo + ~20 s model load |

Verified on Windows 11 with an RTX 4060 Ti 16 GB and an RTX 5070 12 GB, 16 GB
RAM. More detail and the exact package list:
[docs/requirements.md](docs/requirements.md).

## Supported formats

- **Input:** JPG, JPEG, PNG, WEBP, BMP, TIF, TIFF; `.lforge` projects.
- **Output:** binary STL (mm), SVG (mm), `.lforge` project.

## Configuration

LineForge needs no configuration to start. Settings, presets, models, cache
and logs live in `%APPDATA%\LineForge` (and the environment in
`%LOCALAPPDATA%\LineForge`). See [docs/configuration.md](docs/configuration.md).

## Troubleshooting

See [docs/troubleshooting.md](docs/troubleshooting.md) and the
[FAQ](docs/faq.md). The log file is `%APPDATA%\LineForge\lineforge.log`.

## Known limitations

- Windows only; the installer, shortcuts and `start.bat` are Windows-specific.
- The AI illustration engine needs an NVIDIA GPU with CUDA and about 16 GB of
  free disk for its weights.
- In group photos the Hybrid engine may merge overlapping people into one
  outline; try the AI illustration engine for those.
- A portrait face is drawn with a few simple lines by design in the outline
  styles. The Classic **Detailed** face mode and the AI engine add more.
- The bundled Bambu Studio CLI slices up to about 100 mm model height. For
  taller models use the normal slicer interface.
- Quality is judged visually: automated tests prove geometry, watertightness
  and formats, not artistic taste.
- This is a release candidate (`2.0.0-rc.1`). Report problems through the issue
  templates.

## Roadmap

- Improve Hybrid handling of overlapping people and busy backgrounds.
- More line styles and a preset gallery.
- Tested packages for Linux and macOS (not yet supported).
- Optional multi-plate layout for very wide models.

Items on the roadmap are plans, not promises. Discuss them in
[Discussions](https://github.com/3Dlineart/Core-Repo/discussions) or open a
feature request.

## Project structure

```
main.py                    entry point (GUI, --probe)
core/                      UI-independent engine and file formats
  local_ai/                Hybrid, AI illustration, Classic helpers, model manager
  planar_generator.py      flat line sculpture (the printable model)
  line_simplify.py         stroke cleanup and end-loop trim
  geometry_generator.py    classic mesh generation and preview parts
  stl_exporter.py          binary STL with read-back check
  svg_exporter.py          SVG paths in millimetres
  project.py               .lforge save/load
  settings.py              parameters and built-in presets
ui/                        Qt widgets, canvas, 3D preview, dialogs, theme
assets/                    logo, icon, samples, style references, YuNet model
presets/                   built-in preset files
tools/                     setup builder, installer, functional renderers
tests/                     pytest suite and real-photo fixtures
docs/                      guides and screenshots
.github/                   CI, release workflow, issue and PR templates
```

## Testing

```bat
.venv\Scripts\python.exe -m pytest -q
```

The suite runs headless (Qt offscreen), without a GPU, model weights or
network. GitHub Actions runs the same tests on Windows and Ubuntu for every
push and pull request; the workflow is in
[`.github/workflows/ci.yml`](.github/workflows/ci.yml). Performance numbers in
this README are measurements, not CI results.

## Contributing

Contributions are welcome. Read [CONTRIBUTING.md](CONTRIBUTING.md) first; it
covers setup, tests, the installer build and the pull request rules. By taking
part you agree to the [Code of Conduct](CODE_OF_CONDUCT.md).

- Report bugs and request features with the
  [issue templates](https://github.com/3Dlineart/Core-Repo/issues/new/choose).
- Ask questions in [Discussions](https://github.com/3Dlineart/Core-Repo/discussions).
- More help in [SUPPORT.md](SUPPORT.md).

## Security

Please report vulnerabilities privately through
[GitHub security advisories](https://github.com/3Dlineart/Core-Repo/security/advisories/new).
See [SECURITY.md](SECURITY.md).

## License

LineForge is released under the [Apache License 2.0](LICENSE).
Third-party models and libraries keep their own licences; the FLUX.2 [klein]
4B and SAM weights are Apache-2.0 but are not covered by LineForge's licence
and are not bundled in the repository or installer. See
[CREDITS.md](CREDITS.md).

## Credits

Built by the LineForge contributors (3Dlineart). Thanks to the open-source
projects that make it possible: PySide6, OpenCV, NumPy, SciPy, trimesh,
manifold3d, Diffusers, Transformers, segment-anything-py, the FLUX.2 [klein]
team, Meta SAM, NVIDIA SegFormer and OpenCV Zoo YuNet. Full list and licences:
[CREDITS.md](CREDITS.md).

## Documentation

| Guide | Contents |
|---|---|
| [Installation](docs/installation.md) | Installer, `start.bat`, source setup, uninstall, building the installer |
| [Usage](docs/usage.md) | Workflow, engines, sculpture rules, printing, shortcuts |
| [Requirements](docs/requirements.md) | OS, hardware, software, formats, tested printer |
| [Configuration](docs/configuration.md) | File locations, settings, model catalogue, CLI |
| [Troubleshooting](docs/troubleshooting.md) | Common problems and fixes |
| [FAQ](docs/faq.md) | Frequent questions |
| [Changelog](CHANGELOG.md) | Release history |
| [Contributing](CONTRIBUTING.md) | Development setup, tests, PR rules |
| [Code of Conduct](CODE_OF_CONDUCT.md) | Community standards (Contributor Covenant 2.1) |
| [Security](SECURITY.md) | Private vulnerability reporting |
| [Support](SUPPORT.md) | Where to get help |
| [Credits](CREDITS.md) | Third-party models, libraries and licences |
