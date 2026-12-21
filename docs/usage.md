# Usage

![LineForge main window](images/app-main.png)

## The workflow

1. **Start LineForge** and press **Import photograph** (or drop a JPG, PNG,
   WEBP, BMP or TIF file onto the window).
2. **Choose the engine** in the left sidebar:

   | Engine | What it does | Needs |
   |---|---|---|
   | **Hybrid (photo)** (default) | Draws the visible outline of every person and pet, with simple face features. No generative model, so nothing is invented. | SAM checkpoint + SegFormer masker |
   | **AI illustration** | Redraws the photo in the LineForge line-art style with local FLUX.2 [klein] 4B. | FLUX model (~15.9 GB) and an NVIDIA GPU |
   | **Classic** | The original edge-based continuous-line engine. | nothing |

3. **Line art is generated** and traced into clean vector strokes. A progress
   bar shows what the engine is doing.
4. **Review the result.** Use **Original**, **Line** and **Compare** in the
   centre toolbar. Switch between **2D** and **3D**; the 3D view shows the real
   final mesh on a print plate, like a slicer preview. Drag to orbit it.
5. **Refine:**
   - **Illustration style**: Minimal, Balanced or Detailed.
   - **Sculpture detail** and **Face detail mode** (classic engine).
   - **Width** in millimetres; height follows the aspect ratio.
   - **Line thickness** and **Model depth**.
   - **Erase**: drag over an unwanted line in the 2D line view. The stored
     illustration is cleaned on this computer and traced again.
   - **Regenerate line art** runs the engine again (for AI: a new generation).
     Changing width or thickness only re-vectorises and never reruns a model.
6. **Export:**
   - **Export STL** opens a review dialog with the real width, height, depth,
     triangle count and mesh validation, then saves a binary STL in
     millimetres. A model is blocked when it is not watertight or has more
     than one component.
   - **Export SVG** saves the flat vector paths.
   - **Save** stores the project as `.lforge`, including the embedded
     illustration, so reopening it never reruns the engine.

## Keyboard shortcuts

| Shortcut | Action |
|---|---|
| `Ctrl+N` | New project |
| `Ctrl+O` | Open project |
| `Ctrl+S` | Save project |
| `Ctrl+Z` / `Ctrl+Y` | Undo / redo |
| `Ctrl+E` | Export STL |

## The 3D sculpture

The printable object is the line drawing itself:

- Every stroke gets a real width (1.8 mm by default) in the drawing plane.
- Small gaps up to 4 mm are closed with a short connector. Islands that would
  need a longer bar are dropped.
- A tiny loop at the end of an open line is cut so it cannot print as a
  scissor handle. Closed rings such as a pet's eye stay.
- The drawing is joined with a rail and a foot and extruded to one flat plate
  (3 mm) that stands upright, so it can be sliced without supports for the
  base.

The **Line** view, the SVG and the STL all use the same final geometry.

## Printing

- Slice the exported STL upright with the foot on the build plate, as the 3D
  preview shows it.
- LineForge models were tested on a Bambu Lab P1S. A 100 mm model sliced and
  printed successfully. The bundled Bambu Studio CLI slices up to about 100 mm
  height; taller models need the normal slicer profile.
- Use a brim when the foot is narrow, and check the first layer in the
  slicer's preview.

## Projects, presets and settings

- Projects: `.lforge` files (JSON with the embedded original and illustration).
- Presets: the five built-in presets (portrait, pet, object, logo,
  architecture) plus your own saved presets.
- Settings are stored in `%APPDATA%\LineForge\config.json`; see
  [configuration.md](configuration.md).
