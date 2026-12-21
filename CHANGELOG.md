# Changelog

All notable changes to LineForge are listed in this file. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/).

## [2.0.0-rc.1] - 2026-12-21

First release candidate of LineForge 2.0. Earlier work was published only as
an internal prototype (`v1`, release `lineforge_EXE`); there is no earlier
public changelog.

### Added

- **Flat line-sculpture engine** (`core/planar_generator.py`): each stroke is
  given a real width in the drawing plane, joined by a short connector
  (at most 4 mm) or dropped, unified with a rail and a standing foot, and
  extruded into one watertight body. The old round-wire engine was kept only
  for comparison.
- **Erase brush** on the 2D preview: drag over a false line and the stored
  illustration is cleaned locally and traced again. No AI call is made.
- **Slicer-style 3D preview**: print plate with grid, perspective camera,
  depth-sorted filament shading, soft shadow and a real-size card.
- **End-loop trim**: a tiny loop at the end of an open line is cut so it does
  not print as scissor handles. Closed rings (animal eyes, noses) stay.
- **Compact end connectors**: islands farther than 4 mm are dropped instead of
  being joined with a long visible bar.
- **Hybrid engine as default**: local SAM, YuNet and SegFormer derive the line
  art from the photo. Touching people and pets get separate masks. No
  generative model draws anything.
- **AI illustration engine** (optional, local FLUX.2 [klein] 4B, Apache-2.0)
  and the **Classic** fallback engine.
- **Windows setup** `LineForge-Setup-x64.exe`: bundles the application files,
  installs Python and packages, downloads the local engines, creates Start
  Menu and Desktop shortcuts and registers a clean uninstall entry.
- **About dialog** with version, links and licence information.
- Project files: `LICENSE` (Apache-2.0), `CONTRIBUTING.md`,
  `CODE_OF_CONDUCT.md`, `SECURITY.md`, `SUPPORT.md`, `CREDITS.md`, issue and
  pull request templates, documentation in `docs/`, and GitHub Actions for
  tests and releases.

### Changed

- The 3D model stands upright in STL for direct slicing; the 2D **Line**
  view, SVG and STL use the same geometry.
- The icon is a real multi-size Windows icon (`assets/icon.ico`), used by the
  app, shortcuts and the setup executable.
- `start.bat` fixed: an `echo` line with parentheses broke the batch parser.

### Fixed

- False “saddle” ring near a head is gone (it was a dropped island).
- False “scissors” loop at the dog's leash is trimmed.
- A 5.7 mm bar between a dog eye and an eyebrow is no longer added.
- The 3D view shows the real final model, not an approximation of the sketch.

### Known limitations

- Windows 10/11 only. The Python code is portable but the installer and
  shortcuts are Windows-specific.
- A 12 GB NVIDIA GPU is needed for the optional AI illustration engine; the
  Hybrid engine also works on CPU (slower).
- The bundled Bambu Studio CLI slices models up to about 100 mm height; larger
  models need the full slicer profile.
- Quality depends on the photograph: groups, overlapping people and busy
  backgrounds can simplify differently.

[2.0.0-rc.1]: https://github.com/3Dlineart/Core-Repo/releases/tag/v2.0.0-rc.1
