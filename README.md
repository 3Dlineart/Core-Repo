# LineForge / LineArt Studio

**Turn a photograph into a clean line-art illustration, then into a printable 3D line drawing.**

LineForge is a Windows desktop application with three generation engines:

- **Hybrid (default).** The line art is traced directly from the photograph with local
  SAM, YuNet and SegFormer. SAM gives every person and pet its own exact mask, so touching
  subjects no longer merge into one blob. No generative model draws anything, so nothing
  can be invented; the only download is the 358 MB SAM checkpoint, once.
- **Local AI.** FLUX.2 [klein] 4B redraws the photograph in the approved LineArt Studio
  house style, on this computer, using the NVIDIA GPU. It is free, private and uses **no
  API key, account, subscription, credits or external image service**.
- **Classic (fallback).** The original semantic-outline engine remains available and works
  with no model download.

All three engines feed the same vector/mesh pipeline, so the preview, SVG and STL always
share the same geometry.

![LineForge desktop application](assets/screenshot.png)

---

## What changed in 2.0

- **OpenAI was removed from the product.** There is no API-key setup window, no key is read
  at startup, and the `openai`/`keyring` packages are no longer dependencies. A fresh
  install starts normally with no key and no network.
- **A real local image-editing model is integrated.** FLUX.2 [klein] 4B is loaded and
  driven in-process through `diffusers`; it receives the customer photograph **and** a
  figure-free stroke sample derived from the approved style plate.
- **The output is no longer forced into one Eulerian path.** The local vectoriser emits
  one clean, smoothed stroke per ink component. This removes the visible “bridge” lines
  that made earlier AI/classic results look like traced edge maps.
- **The admin panel now manages the local engine**: model download, verification, GPU and
  VRAM status, precision, resolution, test generation and removal.
- **The classic engine is unchanged and still selectable.**

---

## Why this model

The requirement is commercial use, photo interpretation, reference-image style
conditioning, and a real fit on an RTX 5070 (12 GB VRAM) with 16 GB of system RAM.

| Candidate | Licence | Verdict |
|---|---|---|
| **FLUX.2 [klein] 4B** | **Apache-2.0** | **Selected.** Native image editing and multi-reference conditioning, ~13 GB bf16 / ~8 GB fp8, runs 4-bit on 12 GB. |
| FLUX.1 Kontext [dev] | FLUX non-commercial | Rejected: commercial use requires a paid BFL licence. |
| FLUX.1 [dev] / FLUX.2 [dev] / [klein] 9B | FLUX non-commercial | Rejected for the same reason. |
| Qwen-Image-Edit-2511 | Apache-2.0 | Rejected: 20B weights do not fit 16 GB RAM even at 4-bit. |
| SDXL + ControlNet + IP-Adapter | OpenRAIL / Apache | Viable and commercial, but weaker at multi-person photo editing and needs several separately licensed add-ons. |

FLUX.2 [klein] 4B is ungated on Hugging Face and is downloaded from
`black-forest-labs/FLUX.2-klein-4B`. Its model card and `LICENSE.md` are stored with the
weights. **Apache-2.0 permits commercial use**; keep the licence notice when redistributing
the weights. This is a summary, not legal advice.

### Why not ComfyUI?

ComfyUI was evaluated as the host. It is an excellent workflow tool, but it would require a
second Python environment, a second long-running server, a separate model directory and a
workflow the customer must not have to operate. The app therefore uses the same diffusers
pipeline in-process, which is fully managed by LineArt Studio. The engine boundary is kept
in `core/local_ai/service.py`, so a future ComfyUI or external provider can be added behind
it without touching the UI. An external provider is **disabled by default** and no code path
can call one in 2.0.

---

## Alternatives tested for the 2026 rebuild

The owner rejected the previous edge-derived results. Four local architectures were
built and measured on the RTX 4060 Ti before choosing the engine:

| Approach | What it produced | Verdict |
|---|---|---|
| **FLUX.2 [klein] 4B img2img** (the installed model, bf16, style plate + prompt) | Clean house-plate line art, the same woman and dog, 10 strokes, a watertight STL. | Kept as the optional **AI illustration** engine. 443–501 s at 768 px, and a 4-image batch ran out of memory; not the default. |
| SDXL 1.0 + LineAniRedmond lineart LoRA, image-to-image | At strength 0.6 the photograph was barely restyled; at 0.85–0.95 it invented two different people and removed the dog. | Rejected: it cannot stylise and preserve at the same time. |
| SDXL + Canny ControlNet on the photo-derived lineart, same LoRA | 18 s, but it turned the dog into a second human head and produced a beige pencil texture. | Rejected: the control lines are ambiguous to the model. |
| **Informative Drawings** (Chan et al., CVPR 2022, MIT, 17 MB ONNX) | Fast (0.2–1.3 s) and structurally accurate — it found the dog, the face and the hoodie with no background invention — but the output is a pencil sketch with fur, wrinkles and paper noise. | Rejected as the final renderer. Its lines fragment into hundreds of dashes when vectorised, and aggressive simplification turns them into loops. |
| **SAM instances + photo-derived rendering** (ViT-B, Apache-2.0, 358 MB) | One accurate, separate mask per person and pet; smooth closed outlines with arm holes; simple facial features. 7–24 s per photograph. | **Selected as the default.** It is the only approach that preserved the woman *and* the dog as separate, recognisable subjects without texture or invention. |

The rebuild therefore replaces the union silhouette with SAM instances and keeps the
generative model as an optional richer style. The four-photo test set lives in
`tests/real/artistic/` (original, illustration, SVG, STL and report per photograph);
`family6` supplies the complex outdoor background, the other three the single person,
couple and pet cases.

## Instance silhouettes (why the blob disappeared)

The previous hybrid asked SegFormer for "the subject" and drew the outline of that union.
A woman holding a dog is one connected region in that mask, so the result was a single
blob: no dog, no readable person.

`core/local_ai/instances.py` now asks a different question — *which separate things are in
the frame?* SAM (Segment Anything ViT-B, Apache-2.0, local) is prompted at the faces YuNet
already found, and at the part of the subject mask that no person covers (the pet). Each
returned mask is one instance. The renderer draws every instance's external contour and
its real holes (arm gaps, the space between two people) as one smooth, uniform stroke.

* No Canny, no edge thresholds, no texture: every line is a boundary of a segmented
  region, not a contrast measurement.
* One point per face gives one person; overlapping people can still merge into one
  outline, which is the honest drawing of an overlap.
* A pet is found from the *residual* semantic mask, so it survives even when the owner
  and the animal touch. A pet's head boundary is added as the one internal form that
  makes the silhouette read as an animal.
* Facial features stay the same three-to-six simple lines used before (YuNet landmarks).
* If SAM, its 358 MB checkpoint or the optional package is missing, the renderer falls
  back to the previous union silhouette; the app still works.

Install the checkpoint once (the app never downloads it during a render):

```bat
.venv\Scripts\python.exe tools\fetch_sam.py
```

## Hardware and installation

### Requirements

- Windows 10/11, 64-bit
- Python 3.12+ (tested with 3.14)
- NVIDIA GPU with CUDA, 8 GB+ VRAM recommended (RTX 5070 / 12 GB tested)
- 16 GB system RAM minimum for 4-bit inference
- ~17 GB free disk for the model, plus ~4 GB for PyTorch
- Internet only for the one-time model download

### Install

Easiest: download `dist/LineForge-Setup.exe` from the repository (or build it, see
below) and double-click it. It puts the app files next to the EXE when needed,
installs Python, PyTorch and the packages, downloads the model with visible progress
and starts the app. Running it again only fetches what is missing. If no Python is
found, the official embeddable CPython 3.12 build is downloaded from python.org.
Uninstalling means removing the install folder, `%LOCALAPPDATA%\LineForge` (environment)
and `%APPDATA%\LineForge` (model and settings).

Build the setup EXE from source:

```bat
python -m pip install -r requirements.txt
python tools/build_installer.py
```

That produces `dist/LineForge-Setup.exe` (about 12 MB, no Python needed on the
target machine). Build it on Windows; PyInstaller cannot cross-compile.

Alternative: double-click `start.bat`. On first run it creates `.venv`, installs the CUDA build of
PyTorch (`cu130`), then installs `requirements.txt`, and launches the app.

Manual route:

```bat
python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install torch==2.10.0+cu130 --index-url https://download.pytorch.org/whl/cu130
python -m pip install -r requirements.txt
python tools\fetch_sam.py
python main.py
```

If the CUDA wheel is unavailable, install the standard `torch`; the app will report that
CUDA is unavailable and clearly label CPU fallback (which is extremely slow for this model).

### Install the model (once)

1. Open **Local AI settings** in the left sidebar.
2. Check the GPU/VRAM row and press **Download model**.
3. The download is about 16 GB. Progress, speed and verification are shown in the dialog.
4. Press **Test generator** to load the model and produce a real small illustration.

Weights live in `%APPDATA%\LineForge\models\flux2-klein-4b`, outside the source tree. The
download only fetches the diffusers layout; the duplicate 7.75 GB single-file checkpoint in
the repository is skipped. An interrupted download is detected as **Incomplete** and the
button changes to **Resume download**.

No customer action is required after installation. Importing a photograph starts the fast,
deterministic hybrid engine; choose **AI illustration** for the hand-drawn house-plate
style (slower, needs the model).

---

## Quick start

1. Launch LineForge.
2. **Import photograph** or drop a JPG/JPEG/PNG/WEBP/BMP/TIF onto the window.
3. The photo is analysed and reduced to **one clean outline per person and pet** (Hybrid,
   the default; **AI illustration** redraws it with the optional FLUX model); the drawing is
   traced and the 3D mesh is built. No image leaves the computer.
4. Use **Hybrid (photo) / AI illustration / Classic** to switch engines. **Regenerate line
   art** forces a new trace (hybrid) or a new local generation (AI); changing width or line
   settings only re-vectorises the saved illustration and never re-runs a model.
5. Choose **Original**, **Line** or **Compare** in the centre, and open **3D** to orbit the
   mesh.
6. **Export SVG** for the flat paths, **Export STL** for the printable model, or **Save** the
   `.lforge` project. The illustration is embedded in the project, so reopening it never
   re-runs the model.

### Keyboard shortcuts

| Shortcut | Action |
|---|---|
| `Ctrl+N` | New project |
| `Ctrl+O` | Open project |
| `Ctrl+S` | Save project |
| `Ctrl+Z` / `Ctrl+Y` | Undo / redo |
| `Ctrl+E` | Export STL |

---

## The hybrid engine (default): photo-derived line art

`core/local_ai/hybrid.py` is the fast, deterministic engine: it derives a *drawing* from the
photograph without a generative model. Since v3 it draws **instances**, not edges:

1. **Instance segmentation** — SAM is prompted at every YuNet face and at the animal part
   of the SegFormer subject mask. Each person and pet becomes its own mask, even when they
   touch (`core/local_ai/instances.py`).
2. **One outline per instance** — every external contour and every real hole is approximated,
   Chaikin-smoothed and drawn at the same printable weight. An arm gap stays open; two
   people are two outlines, never one blob.
3. **Internal form** — a pet's head boundary is the only internal line the silhouette needs;
   it is clipped inside the animal so the dog reads as a head and body, not a fur-shaped
   blob.
4. **Facial features** — two almond eyes, a nose bridge plus base and one mouth curve, built
   from the YuNet landmarks. Balanced/Detailed add eyebrows and a lower lip; nothing else is
   drawn inside the face.

If the SAM package or its checkpoint is absent, the engine falls back to the v2 union
silhouette (SegFormer outline plus coarse internal forms), so an offline installation still
produces a drawing.

## Line sculpture (3D)

The finished physical object is the drawing itself, not a bundle of round tubes.
For an illustrated line drawing (`LinePath.parts`), `core/planar_generator.py`

1. runs the semantic simplifier (below);
2. gives every remaining stroke a real width in the drawing plane (1.8 mm by
   default) with round caps and joins;
3. connects leftover islands with one short, visible connector (at most 4 mm),
   or drops an island that would need a longer bar;
   a line that ends in a tiny eyelet loop (a clip or grommet) is cut at the
   loop: in a print that loop reads as scissor handles;
4. unions the drawing with a horizontal rail and extrudes it to one plate
   (3 mm);
5. unions that plate with a solid foot, so the model stands by construction.

Every wall is vertical.  There are no near-horizontal wires, no floating caps
and no hidden 3D tube union: the 2D footprint *is* the sculpture.  The old round
wire engine and the flat cutout remain for comparison and for old projects with
`wire_mode = false`.

### Preview and STL are the same geometry

`PlanarResult` returns the final stroke set and the final footprint next to the
mesh.  The 2D **Line** view draws `ModelResult.preview_parts` (not the AI
illustration and not the pre-simplification trace); the 3D view draws
`model.mesh`; the STL is written from that same mesh.  If a face is removed, it
is absent from both previews.  If a connector is added, both previews show it.

The **3D** view is a real slicer-style preview: the exported mesh, standing on a
build plate with a grid, perspective and filament-like shading.  The first
finished model of a session opens in that view; **2D** returns to the drawing.

### Remove a wrong line without a new AI run

A leash, a saddle or another object from the photograph can survive the local
redraw.  Press **Erase** in the toolbar, then drag over that line in the 2D
view.  The app whitens exactly that part of the saved illustration and re-traces
it on this computer; the 2D preview, 3D mesh and STL all rebuild from the edited
drawing.  The AI model is not loaded again and no API is called.  The edit is
saved with the project; **Generate** makes a fresh illustration.

### Detail modes

The sculpture keeps only the lines that carry the likeness.  Three modes are
available in the right sidebar under **Line & depth**:

| Mode | Strokes (woman + dog) | Line width |
| --- | --- | --- |
| Minimal | up to 12 | 1.8 mm |
| Balanced (default) | up to 24 | 1.8 mm |
| Detailed | up to 46 | 1.8 mm |

`core/line_simplify.py` removes tiny marks, near-duplicate parallel lines and
small floating details.  Human faces are found with YuNet on the illustration
and cleared inside their own box, so eyes, brows, nose and mouth go.  Nothing
outside a face box is erased: an animal's ears, muzzle, nose loop and collar
survive.  The largest contours are protected and no global smoothing is applied.

Wire tracing uses one clean stroke per skeleton branch (`wire_detail` in
`generate_lineart_path`).  The local FLUX illustration itself is not changed and
the FLUX engine is untouched.

```
python tools\render_sculpture.py illustration.png out --mode balanced --width 100
python tools\draw_strokes.py illustration.png out\strokes
python tools\layer_check.py out\sculpture.stl
```

Each run writes `sculpture.stl`, `preview_2d.png` (the exact plate cross-section),
`preview.png` and `preview_front.png` (the same mesh), and a report with
watertightness, volume, component count, connectors and line widths.  STL files
are written upright for the slicer: Z up, the foot on z = 0, coordinates in the
positive quadrant.  `layer_check` cuts the mesh at every 0.2 mm layer and checks
that each layer overlaps the one below.

The four test photographs are in `tests/real/artistic/` (`selfie_woman_dog`,
`couple`, `family6`, `shirt`, plus `dog`).  Each folder holds the AI
illustration, the planar STL, both previews and the report; the sliced print
tests are in `planar_slice_test/` next to them.

The raster then goes through `generate_lineart_path` (skeletons, smooths and simplifies one
clean stroke per ink component) and `build_model` (buffer, mounting rail, manifold
three-dimensional bridging of islands, watertight validation). Preview, SVG and STL share
one geometry.

### Print-aware composition

- **One uniform stroke weight.** Every line is drawn at the same weight, so the raster already
  matches the physical 0.9 mm line instead of looking like a pencil study.
- **No double outlines.** Internal lines closer than 1.4% of the long edge to the silhouette
  are removed; they would read as a second contour and fuse with it in the print.
- **No beads.** Strokes shorter than the style's minimum (3.8–7% of the long edge, i.e. a few
  millimetres on a 100 mm piece) are discarded before vectorising.
- **No background islands.** Internal lines are gated to the subject; only sessionless
  keep-background mode uses the old edge fallback.
- **One body.** The existing geometry stage unions all strokes with the mounting rail and its
  tab, bridges leftover islands invisibly in 3D, and refuses to export a multi-body mesh.

### Styles

`Minimal`, `Balanced` and `Detailed` in the sidebar are the primary artistic control. They
change the internal-line budget and the coarse-edge threshold; the numeric sliders only
fine-tune them (the Detail slider cannot turn Minimal into an edge map).

| Style | Internal lines | Shortest accepted line | Eyebrows / lower lip |
|---|---:|---:|---|
| Minimal | 2 | 7.0% of the long edge | no / no |
| Balanced (default) | 7 | 5.0% | yes / yes |
| Detailed | 12 | 3.8% | yes / yes |

### What still needs the AI engine

The hybrid engine depends on the subject mask. When several people overlap, SegFormer can
merge them into one silhouette; the hybrid then draws one group outline plus a few internal
forms, while the local AI engine redraws each person. Use **AI illustration** for group
photographs and the house-plate look, and the hybrid for instant, fully deterministic
tracing of one or two subjects.

### Models and licences (all local, no network at run time)

| Model | Role | Licence | Where |
|---|---|---|---|
| YuNet `face_detection_yunet_2023mar.onnx` | faces + 5 landmarks | MIT | shipped in `assets/models/` |
| SegFormer-B0 ADE20K (`nvidia/segformer-b0-finetuned-ade-512-512`) | subject/background mask | NVIDIA model licence, weights on Hugging Face | cached once under `%APPDATA%\LineForge\models\segmentation` |
| SAM ViT-B (`sam_vit_b_01ec64.pth`) | one mask per person and pet | Apache-2.0 | `%APPDATA%\LineForge\models\segment_anything`, installed by `tools/fetch_sam.py` |
| OpenCV / NumPy / SciPy | all edge and raster processing | Apache-2.0 / BSD | already in `requirements.txt` |

There is no separate installation step: the hybrid engine needs no FLUX weights. The
SegFormer weights download once on first use (a few hundred MB) and are then read from disk;
if they cannot be loaded the renderer still works and simply keeps the background.

### Settings and workflow

The sidebar selector offers **Hybrid (photo)**, **AI illustration** and **Classic**. In the
hybrid panel, **Illustration style** switches between Minimal, Balanced and Detailed; the
numeric sliders only fine-tune that choice. `Detail` also lowers the coarse-edge threshold a
little, `Smoothness` still smooths the vector, and the model thickness slider sets the
printed line width. **Keep the background** bypasses the subject gate. **Regenerate line
art** re-traces; compare with **Original / Line / Compare** and review before exporting.

### Measured hybrid results

`tools/render_hybrid.py` on the real fixtures (RTX 4060 Ti; the first call of a process
includes the SAM load, later calls reuse it):

| Photo | Style | Subjects | SVG paths | STL triangles | Watertight | Time |
|---|---|---:|---:|---:|---|---:|
| selfie (woman + dog) | Balanced | 2 | 9 | 19,992 | yes, 1 body | 24.2 s (cold) |
| `shirt.jpg` | Balanced | 1 | 9 | 16,864 | yes, 1 body | 7.9 s |
| `couple.jpg` | Balanced | 2 | 11 | 19,736 | yes, 1 body | 7.4 s |
| `family6.jpg` | Balanced | 6 | 4 | 33,388 | yes, 1 body | 9.9 s |

Every folder under `tests/real/artistic/` contains the original, the illustration, the SVG,
the STL and a report with exactly these numbers. The minimal selfie keeps 8 vector outline
parts (`diagnose_hybrid.py --style minimal`) and a watertight 19.3k-triangle mesh.

The old edge-union engine produced 120–241 ink components on the same photographs; the
instance engine produces a handful of deliberate outlines. Ink density is no longer a
useful proxy: a silhouette drawing is mostly contour, not texture.

Run it yourself on any folder:

```bat
.venv\Scripts\python.exe tools\render_hybrid.py tests\real out\hybrid
.venv\Scripts\python.exe tools\render_hybrid.py tests\real out\minimal --style minimal
```

It writes original/line-art/compare PNGs, the SVG and a JSON report per photograph. Visual
review of `shirt`, `hoodie`, `couple`, `family6` and `tshirt` confirmed the single-weight
outline, the three facial features and the absence of fur/fabric texture; `family6` also
showed the mask limitation described above (one merged group silhouette), which is why the
AI engine remains the recommended path for groups.

### Diagnosing a bad trace

When a photograph produces a weak drawing, look at every stage instead of guessing:

```bat
.venv\Scripts\python.exe tools\diagnose_hybrid.py photo.jpg out\diag
.venv\Scripts\python.exe tools\diagnose_hybrid.py photo.jpg out\diag --no-segmentation
.venv\Scripts\python.exe tools\diagnose_hybrid.py photo.jpg out\diag --alt
```

It writes `01_original` … `12_stl_projection` (prepared image, subject mask and overlay,
silhouette, internal forms, face features, hair zone, combined, cleaned, final raster, SVG
preview, STL projection) plus `report.json` with the pixel count of every stage and the
chosen style. Add `--style minimal|balanced|detailed` to diagnose a specific style.
`--no-segmentation` renders without a subject mask, `--alt` adds the old
morphological/adaptive edge detector for comparison. The diagnostic tool calls the same
`combine_layers()` as the app, so a saved layer is exactly the layer the render used.

One measured bottleneck worth knowing: `contract_short_edges` used to re-scan the whole
stroke graph for every single merged 1–2 px skeleton edge. On a photo-derived drawing that
was ~150 million iterations (minutes). It now sweeps the edge list once per pass, and the
vectoriser keeps the component Euler walk, so the vector stage stays around 25 s for a
1200×1599 photograph instead of stalling.

---

## The generation pipeline (local AI engine)

### Stage 1 — Analyse the photograph (`core/local_ai/engine.py`)

YuNet face detection and the classic scene analysis count people and locate faces. The
count is added to the prompt (“exactly N people”), and the aspect ratio determines the
output canvas. This stage never gates generation: if detection fails, the model still sees
the photograph.

The same analysis builds a **subject mask** with a locally cached SegFormer-B0 (ADE20K)
model. Person, animal and object classes are kept; ground classes such as road and earth
are treated as support so a bicycle or cart is not mistaken for background. The mask is
dilated adaptively (1.2–3.2% of the diagonal, depending on how far the drawn contour sits
from it) and is used **only as a protection zone**, never as a crop. When no reliable
subject is found the audit reports `available: false` and removes nothing.

### Stage 2 — Local AI illustration

The pipeline sends the customer photograph (the **content** reference) plus style
conditioning to `Flux2KleinPipeline` with `num_inference_steps=4`, `guidance_scale=1.0`,
the configured resolution and a seed. The style reference is a **figure-free crop of line
work** from the approved family plate: it supplies the uniform line weight and curve
language, but no people or composition to copy.

Full family plates were tested and rejected for production: even with an explicit “exactly
N people” instruction they made the model add people who were not in the customer photo
(a third person in a couple and a seventh in a six-person family). The figure-free crop
kept one, two and six subjects correct in end-to-end tests, so it is used for every photo.
The prompt (`core/local_ai/prompts.py`, currently `local-house-v16`) is explicit about the
house style and the rejected failure modes: no individual hair strands, no traced wrinkles
or fabric texture, no double outlines, no background, no edge-map look, no extra or missing
people. It is routed by composition: a close-up portrait, a portrait whose body is in frame
(the body instruction is inserted only there, directly after the framing paragraph), a
full-body/group scene, or an animal/object subject.

The face is no longer blanked: the prompt asks for exactly three features (two simple
almond eyes, one nose line, one mouth line) and forbids everything else. The same
Minimal/Balanced/Detailed setting changes the line budget text in the prompt, and the
style is part of the cache key, so switching style cannot return the other style's cached
illustration.

Every variant is measured against the engine’s hard 512-token window with the model's own
tokenizer; the longest is now 495 tokens (portrait + body + animal). Token overflow is not
harmless: a 612-token version silently dropped the animal instruction at the end and the
model removed a dog from the frame. The prompt does **not** contain or reference the failed
comparison outputs.

Input images are limited and the output aspect follows the photograph. A generation can be
cancelled, and the request timeout is enforced between denoising steps.

Measured on the development RTX 4060 Ti (16 GB, 4-bit): a 768 px, 4-step generation takes
**443–501 s**, including model load. The line quality is the house-plate quality, but it is
not interactive; the hybrid engine is the fast path. On that GPU the 4-bit model fills
15.7 of 16.0 GB, which is why the steps are slow.

Verified end to end on the selfie (woman + Australian shepherd): after the token-window and
subject-class fixes the dog is drawn instead of deleted, and the result traces to 10 clean
strokes with 0 breaks and a watertight, single-body 100 × 104 × 3 mm mesh (35.6k triangles).

### Stage 2b — Subject-aware ink audit (`core/local_ai/ink_audit.py`)

After cleanup the raster is measured, not approved by eye: ink outside the subject zone,
stray components, border ink, contour completeness and the share of ink outside the mask.
The report is stored in the result and its metadata.

Cleaning is deliberately conservative. Whole connected components are removed only when
less than 10% of their pixels fall inside the protected zone; components between 10% and
55% are reported as boundary overshoot and kept. The subject classes include the ADE20K
companion animals (dog, cat, bird, horse, sheep, cow, elephant, bear, zebra, giraffe),
so a pet drawn beside its owner is protected instead of being deleted as background. A mass removal above 60% of all ink is
refused because it means the mask is badly aligned. Inside a garment, a detached small
stroke is removed only when the photograph shows no colour boundary there (Lab ΔE), so a
dark waistcoat over a pale shirt survives while a placket or seam does not. Ink is never
cut in half, so hair, beards, animal fur and the outer contour cannot be eroded by the
filter. Duplicate figures, printed patterns and folds that the model draws **attached** to
the real contour cannot be separated safely; they are reported instead of guessed away.

### Stage 3 — Conservative cleanup (`core/local_ai/cleanup.py`)

Only what a raster needs: invert a wrongly inverted canvas, make near-white paper true white,
threshold the antialiased ink once, close 1-pixel pinholes, remove specks below four parts per
million and reject blank/non-white results. There is no smoothing, eroding or thickening
that could hide a bad drawing.

### Stage 4 — Vectorisation (`core/local_ai/vectorize.py`)

Threshold → Zhang–Suen skeleton → junction graph → spur/loop pruning → **one smoothed,
ordered path per connected ink component**. Each part is Chaikin-smoothed, resampled and
simplified. Retracing inside a component is invisible; bridges between components are not
added at all. SVG contains multiple `<path>` elements when the drawing needs them.

### Stage 5 — STL (`core/geometry_generator.py`)

Each vector stroke is buffered at the house weight (0.9 mm at 100 mm width) with round caps
and joins. The buffer union includes the full-width mounting rail; separate stroke islands
are joined to the nearest boundary with a hidden 0.3 mm connector and extruded with
`manifold3d`. The result is one watertight, printable body whose 2D projection matches the
SVG.

### House style enforced by both engines

- bold, uniform black line on pure white;
- smooth rounded curves, round caps and joins;
- hair as an outer silhouette with a few large masses;
- calm faces with two simple eyes, one nose line and one mouth line;
- simplified clothing contours;
- natural proportions, same people, poses and composition;
- no colour, grey, shading, texture, frame or background.

---

## Local AI settings

**Local AI settings** shows:

- provider (Local AI), model, licence and commercial-use status;
- installation state, on-disk size, model folder;
- GPU name, total/free VRAM, system RAM;
- selected precision/device and whether the model is loaded;
- generation status and actionable errors;
- download progress and verification result.

Controls: **Download / Resume / Reinstall model**, **Check installation**, **Test
generator**, **Remove model**, **Reset settings**, resolution (768/1024 long edge), steps,
precision (Auto / 4-bit / bf16 / CPU), seed, style-reference toggle, keep-loaded toggle and
cache size/clear.

The customer never needs to open this panel: with the model installed, importing a photo is
the whole workflow.

---

## Performance and memory

- The transformer and Qwen3 text encoder are 4B each. In bf16 they need ~16 GB of weights,
  which does not fit 12 GB VRAM and leaves no room on a 16 GB system.
- On this class of GPU the engine quantises **both** components to NF4 4-bit with
  bitsandbytes. Measured peak on the RTX 5070 during a 512 px test: **5.52 GB allocated,
  6.02 GB reserved**.
  The VAE uses slicing/tiling and attention slicing is enabled where supported.
- Auto precision chooses bf16 on 16 GB+ cards and 4-bit on 8–15 GB cards. CPU is explicit
  and labelled; it is not a silent fallback.
- One model instance is kept loaded between illustrations; changing the model or precision
  unloads it. All generation runs in a worker thread and reports progress.
- CUDA out-of-memory is reported with concrete advice (close other GPU apps, 768 px, 4-bit)
  and the classic engine remains available.

Measured on the reference machine (RTX 5070 12 GB, Ryzen 9 7900X, 16 GB DDR5, 4-bit):

- **25–36 s per photograph** at 1024 px, four steps, including the model load for that
  cold call; the three fresh review generations took 35.2 s, 27.8 s and 27.7 s.
- Model load alone is about 20 s; the 4-step denoise dominates the rest. A 512 px test
  generation, including load, took 30.4 s with 5.52 GB peak VRAM.
- The 15 GB download completed once and is reused without a server process.

The app records duration, seed, resolution and precision in
`%APPDATA%\LineForge\local_ai_usage.json`.

---

## Reliability

The app handles and reports:

- unsupported or corrupt uploads (existing importer, original file never modified);
- oversized uploads (configurable megabyte limit);
- missing, partial or corrupt model files (state is `Not installed` / `Incomplete`);
- failed or interrupted downloads (resume, with the partial directory retained);
- CUDA unavailable, wrong PyTorch build, or insufficient VRAM;
- model load failure and generation failure (no fake success, no placeholder illustration);
- cancellation and timeout;
- vectorisation or STL failure (the existing model export is not overwritten);
- cache failures (the illustration is still returned and can be saved in the project).

Generated illustrations are stored separately from the original photograph in the AI cache
and inside `.lforge`. The source photo is never overwritten.

---

## Tests

```bat
.venv\Scripts\python.exe -m pytest -q
```

Current result: **130 passed**. The suite covers the classic engine, the hybrid engine,
the local AI engine, SVG/STL export, projects and UI, plus:

- hybrid tracing on a synthetic portrait: deterministic output, eye/mouth ink kept,
  background rejected when removed and kept when requested, whole-component gating,
  gap bridging, a blank photograph reporting a clear error, and photo → vectors →
  watertight STL through the real worker;

- subject-mask degradation (no model / no subject → `available: false`, no deletion);
- whole-component ink cleaning and the body-prompt routing/order that fixes the
  crossed-arms and tight-portrait cases;
- the model catalogue’s Apache-2.0/commercial metadata and single-source configuration;
- settings validation, including refusal to enable an external provider implicitly;
- prompt content (hair strands, faces, clothing, exact people count);
- missing / partial / complete model detection and removal isolation;
- GPU precision selection for 12 GB and 32 GB cards;
- multi-component illustration → multiple smooth paths → multi-path SVG → one watertight
  STL body;
- project round-trip of independent strokes;
- the key-free admin dialog and a main window that starts in classic mode without a model;
- requirements containing no `openai` or `keyring`.

The model download, real inference and real-photo quality review are **not** part of the
automated suite because they need 16 GB of weights and a GPU. They are performed manually.

### Real-photo validation (20 November 2026)

Run with the installed 4-bit model, seed 2026, on the three supplied photographs. Fresh
inference, vectorisation and STL export all completed; `report.json` records the details.

| Photo | People detected | Generation | SVG paths | STL triangles | Watertight |
|---|---:|---:|---:|---:|---:|
| `shirt.jpg` | 1 | 35.2 s | 3 | 13,576 | yes, 1 body |
| `couple.jpg` | 2 | 27.8 s | 19 | 38,984 | yes, 1 body |
| `family6.jpg` | 6 | 27.7 s | 4 | 71,416 | yes, 1 body |

The portrait keeps the close-up framing and a completely blank face. The couple and family
keep the correct number and order of people; at that date their faces retained minimal
features (the later raster blanking described above removes them). Side-by-side Classic comparisons are in
`tests/real/comparisons/local_ai/comparison_*.png`. Classic loses the portrait face, merges
the couple's anatomy and draws only part of the six-person family, so the local engine is
the better default. Automated tests cannot prove aesthetic quality; these images are the
review evidence.

---

### Line-only validation (25 November 2026)

40 generation cycles on 16 photographs, each with generation, objective audit, a targeted
fix and a re-check. “Pass” below means: no ink outside the subject, no stray components,
no floating fragments and a complete subject contour. Residual internal clothing detail is
listed separately.

| Photo | Situation | Cycles | Result |
|---|---|---|---|
| `shirt.jpg` | simple background, white shirt | c01–c03, c30, c36 | **pass** — 0 background px, placket fragment removed |
| `family3.jpg` | three people, interior | c04 | **pass** — 0 background px |
| `family6.jpg` | six people + dog, outdoors | c05–c06, c38–c40 | **pass** on background/composition; coat buttons remain |
| `dog_fur_grass_crop.jpg` | dog fur, grass | c09 | **pass** — fur and eyes kept, no grass |
| `dog_fur_closeup.jpg` | dog close-up | c12–c13 | **pass** — animal prompt prevents a human face |
| `person_with_dog.jpg` | person + dog, bench/hedge | c10–c11 | **pass** — full body, dog and leash, no bench/hedge |
| `family4.jpg` | four people, plaid shirts | c23, c37, c39 | **pass** on background; jeans creases remain |
| `tshirt.jpg` | T-shirt, crossed arms | c14–c15, c32–c35 | silhouette pass; one button and a sleeve stripe remain |
| `open_denim_jacket.jpg` | open jacket, two layers | c20–c21 | one person, 0 background; pocket/pattern lines remain |
| `halfzip.jpg` | zip + hood | c16–c17 | **fail** — folds and pockets survive |
| `quarterzip.jpg` | beanie + raised collar | c26–c28 | **fail** — head/beanie drawn distorted by the model |
| `dog_fur_grass.jpg` | wide dog shot, much grass | c07–c08 | **fail** — the model draws a person instead of the dog |
| `street_vendor.jpg` | market stall, bicycle | c18 | **fail** — sign and awning remain; bike/cart correctly kept |
| `people_crossing_street.jpg` | busy street | c19 | **fail** — model hallucinates a fox; mask covers 3% |
| `couple.jpg` | two people | c22 | **fail** — T-shirt fold and facial marks |
| `still_life_objects.jpg` | objects on a table | c24–c25 | **fail** — the object mask includes the armchair/window |

Strictly against every clothing rule (no folds, buttons, patterns or pockets), the cleanest
results are `shirt.jpg`, `dog_fur_grass_crop.jpg` and `dog_fur_closeup.jpg`; even there the
white shirt is a best case. The remaining passes fix the original complaint — background, foreground, grass and floating
fragments — but retain some internal garment detail that the 4-step model draws attached to
the contour.

---

## Project structure

```
main.py                     entry point; no credential setup
core/
  local_ai/
    config.py               model catalogue, licences, paths, settings
    hardware.py             CUDA / GPU / VRAM / RAM detection
    manager.py              download, verify, resume, remove
    hybrid.py               photo-derived pipeline (stages 1-10, no generative model)
    engine.py               diffusers pipeline, 4-bit loading, staged generation
    cleanup.py              conservative raster cleanup
    subject.py              SegFormer subject mask, protection zone, alignment
    ink_audit.py            objective ink audit and conservative cleaners
    faces.py                blank-face raster enforcement
    vectorize.py            multi-stroke vectorisation
    prompts.py              versioned house-style prompt
    style.py                approved style plates
    cache.py                content cache + local usage ledger
    service.py              backend boundary used by the UI
  image_processing.py       import, transforms, tone, background
  scene_analysis.py         faces, people, garment signals
  continuous_path.py        classic Eulerian engine + LinePath (single or multi-part)
  geometry_generator.py     stroke buffers, mounting rail, extrusion, validation
  svg_exporter.py           one or many clean paths, millimetres
  stl_exporter.py           binary STL + read-back verification
  project.py                .lforge save/load, embedded illustration and strokes
  workers.py                Qt workers for model install, inference, vectors, mesh
ui/
  ai_dialogs.py             Local AI settings / install / test
  main_window.py            full customer workflow
assets/style_references/    approved family plates (positive references)
tools/render_hybrid.py      manual batch renderer + comparison/report tool
tests/                      automated suite and real-photo fixtures
```

---

## Honest limitations

- **Hybrid traces what is visible.** A contour that does not exist in the photograph (a
  white shirt against a white background) cannot be drawn; the result is faithful, which
  can be sparser than a hand drawing.
- **The dog has a silhouette, not a face.** SAM segments the animal and its head boundary
  is drawn, but eyes and nose are not inferred; a dog reads through its ears, muzzle and
  body shape. Do not expect portrait detail on a pet.
- **Overlapping people can share one outline.** If two bodies are fused in the photograph,
  SAM often returns one proposal; the drawing then honestly shows one contour. Separate
  people, or use **AI illustration** for that photograph.
- **The instance model is optional.** Without the 358 MB SAM checkpoint the engine falls
  back to the union silhouette, which merges touching subjects. Run
  `tools/fetch_sam.py` once on an offline installation.
- **A local model is probabilistic.** The prompt and stroke reference strongly enforce the
  drawing language, but a hairstyle, overlapping pose or garment can still be simplified
  differently. Review every illustration before printing.
- **Composition can still fail.** A wide shot of a dog produced a person, a busy market kept
  its sign, and a still life kept the armchair. When the subject mask covers only a few
  percent of the frame, the audit says so instead of deleting most of the drawing.
- **The classic engine is still the fallback**, not a guarantee of portrait likeness. The AI
  engine is only the default after its model is installed and `Test generator` succeeds.
- **VRAM is the hard limit.** A 12 GB card runs 4-bit successfully; a smaller card may need
  the 768 px resolution. The model is not silently offloaded to a cloud service.
- **The 3D viewport is a custom QPainter renderer**, not VTK. Mesh validation is geometric,
  not a slicer simulation.
- **The 3D connectors between separate strokes are hidden inside the print** but are real
  geometry. They are not part of the SVG.
- **ComfyUI is not used.** The in-process diffusers engine was chosen so the customer never
  operates a second application. The service boundary leaves room for a ComfyUI backend.
- **Model licences can change upstream.** The catalogue records the licence at integration
  time and the downloaded weights include `LICENSE.md`; verify it before redistributing.
- **Real-photo quality** is judged on the three supplied comparison photographs and reported
  with the delivery; automated tests cannot prove aesthetic quality.

---

## Troubleshooting

| Symptom | Fix |
|---|---|
| App starts in Classic | You explicitly selected Classic in the engine selector; switch back to **AI illustration**. Without an explicit choice, an installed model starts in AI mode. No key is needed. |
| “Model is not installed” | Press **Download model**; it downloads about 16 GB once. |
| Download stuck at “Incomplete” | Check the connection and press **Resume download**. Partial files are reused. |
| GPU row says CPU / no CUDA | Install the CUDA build of PyTorch (see above), then restart. |
| “GPU ran out of memory” | Close other GPU apps, choose 768 px, keep 4-bit precision. |
| Test generator fails | Read the message in Local AI settings; it distinguishes missing dependencies, corrupt weights, OOM and model-load errors. |
| AI result has too much detail | Regenerate with a different seed, or raise the resolution. Do not add aggressive post-processing. |
| SVG export disabled | Generate a line/mesh first; export is enabled only after a valid result. |
| STL export blocked | Read the red mesh-validation line and adjust line width or model width. |

---

*LineForge 2.0 — free local AI illustration plus the classic continuous-line engine.*
