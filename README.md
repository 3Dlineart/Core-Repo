# LineForge / LineArt Studio

**Turn a photograph into a clean line-art illustration, then into a printable 3D line drawing.**

LineForge is a Windows desktop application with two generation engines:

- **Local AI (default once installed).** FLUX.2 [klein] 4B redraws the photograph in
  the approved LineArt Studio house style, on this computer, using the NVIDIA GPU. It is
  free, private and uses **no API key, account, subscription, credits or external image
  service**.
- **Classic (fallback).** The original semantic-outline engine remains available and works
  with no model download. It is kept until the local AI result has been reviewed.

Both engines feed the same vector/mesh pipeline, so the preview, SVG and STL always share
the same geometry.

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

No customer action is required after installation: importing a photograph starts the local
illustration automatically in AI mode.

---

## Quick start

1. Launch LineForge.
2. **Import photograph** or drop a JPG/JPEG/PNG/WEBP/BMP/TIF onto the window.
3. With the model installed, the photo is analysed and redrawn locally; the cleaned
   illustration is traced and the 3D mesh is built. No image leaves the computer.
4. Use **AI illustration / Classic** to switch engines. **Generate illustration** forces a
   new local generation; changing width or line settings only re-vectorises the saved
   illustration and never re-runs the model.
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

## The generation pipeline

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
The prompt (`core/local_ai/prompts.py`, currently `local-house-v15`) is explicit about the
house style and the rejected failure modes: no individual hair strands, no traced wrinkles
or fabric texture, no double outlines, no background, no edge-map look, no extra or missing
people. It is routed by composition: a close-up portrait, a portrait whose body is in frame
(the body instruction is inserted only there, directly after the framing paragraph), a
full-body/group scene, or an animal/object subject.

Every variant is measured against the engine’s hard 512-token window; the longest is 491.
The group text was compressed after a 586-token version silently lost its closing
background instruction and the people count. The prompt does **not** contain or reference
the failed comparison outputs.

Input images are limited and the output aspect follows the photograph. A generation can be
cancelled, and the request timeout is enforced between denoising steps.

### Stage 2b — Subject-aware ink audit (`core/local_ai/ink_audit.py`)

After cleanup the raster is measured, not approved by eye: ink outside the subject zone,
stray components, border ink, contour completeness and the share of ink outside the mask.
The report is stored in the result and its metadata.

Cleaning is deliberately conservative. Whole connected components are removed only when
less than 10% of their pixels fall inside the protected zone; components between 10% and
55% are reported as boundary overshoot and kept. A mass removal above 60% of all ink is
refused because it means the mask is badly aligned. Inside a garment, a detached small
stroke is removed only when the photograph shows no colour boundary there (Lab ΔE), so a
dark waistcoat over a pale shirt survives while a placket or seam does not. Ink is never
cut in half, so hair, beards, animal fur and the outer contour cannot be eroded by the
filter. Duplicate figures, printed patterns and folds that the model draws **attached** to
the real contour cannot be separated safely; they are reported instead of guessed away.

### Stage 2c — Quality gate, repair loop and optional vision check (`core/local_ai/quality.py`)

Every drawing is measured before it can be vectorised (`check_drawing`): line weight,
unfinished contours, floaters, background/foreground ink, garment completeness and the ink
inside garment surfaces (`core/local_ai/ink_audit.py`).

Three of these measurements follow from what the comparisons actually showed, not from
thresholds set by eye:

- **Completeness is judged on the outline, not the filled silhouette.** A portrait whose
  shoulders simply run out of the frame is finished; the earlier area-based check called
  it “41 % complete” and the model kept redrawing a finished drawing. The outline is
  measured per subject, frame edges excluded, with the model's own offset subtracted, and
  a single long hole (more than 6 % of one outline) is still an error.
- **Line weight is measured on strokes only.** Filled masses (a hat band, a face in
  shadow) and the 1-pixel anti-aliasing edge of a shape are not line weight; counting them
  reported bold drawings as “paper thin”. Hair, beard and fur strokes are excluded too,
  because the house style wants them fine.
- **Small components are classified, not filtered.** A fragment is kept when it lies in
  hair, face or fur, or close to another stroke (it is part of a contour); it is removed
  only when it is isolated and outside every protection zone. Duplicated strokes (a
  second, parallel copy with only paper between them) are measured and coached, never
  silently deleted.

Ink inside clothing is erased per stroke, not per area: a fold line, seam or texture
stroke that starts in the middle of a garment and ends inside it is removed whole; the
outer contour, neckline, cuff and the boundary between two garments stay, because they
run along the garment's own edge. Measured problems are repaired
mechanically by `refine_drawing`: whole folds and seams inside clothing are erased (the
outer contour, necklines, cuffs and the boundary between two garments stay), stray
fragments are removed only when they are far from every other stroke and outside hair,
face and fur protection zones, small gaps in a contour are bridged, and thin strokes are
grown to the house weight. Nothing is smoothed or redrawn.

A problem that the mechanics cannot fix triggers a **coached regeneration** with only the
failed rules added to the prompt (`prompts.coach_prompt`). The loop is bounded: at most
`1 + quality_retries` = **3 generations**, of which at most **3 repair attempts**. The
best-scoring drawing is kept and the per-attempt issues, fixes and scores are stored with
the result.

**Vision check (optional, local).** If the owner installs the checker (Local AI settings →
Install checker, ~7 GB, `Qwen/Qwen2.5-VL-3B-Instruct`, Apache-2.0), a second pass compares
the drawing with the photograph and answers eight strict JSON questions: complete,
contours match, clothing outlined, clothing empty, floaters, background noise, missing
parts, invented details. Nothing is uploaded; the model runs on this computer. A rejected
drawing earns one more coached generation inside the same bound. Without the checker the
pixel checks decide alone and the status says so.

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

### Stage 6 — 3D model check (`core/mesh_audit.py`)

The real triangles are audited before export: open edges, non-manifold edges, degenerate
and duplicate faces, bodies that are not connected to the artwork, fragments that merely
touch a clip of the line, and line widths below the printable minimum. Repairs are safe
and bounded (**3 attempts**): duplicate/degenerate faces are removed, islands close enough
to the artwork are joined with a hidden bridge, touching parts are unioned, and when the
lines are too thin the model is rebuilt twice from the vectors with a wider union. The
result is never labelled printable while a problem remains: the status shows the
remaining issues, the repairs tried and the exact export blocker, and the export dialog
refuses the model.

### Stage 7 — Preview and approval (`ui/`)

The Local AI panel shows the seven workflow steps (AI drawing, quality check, AI repair,
vectorising, 3D generation, 3D model check, preview & approval) with done/failed/repair
states. The 3D viewer shows the model with real lighting and allows rotation, zoom, front
and side views, so a defect is visible before printing.

### House style enforced by both engines

- bold, uniform black line on pure white;
- smooth rounded curves, round caps and joins;
- hair as an outer silhouette with a few large masses;
- calm, nearly empty faces;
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

Current result: **99 passed**. The suite covers the existing classic engine, SVG/STL export,
projects and UI, plus:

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
tests/                      automated suite and real-photo fixtures
```

---

## Honest limitations

- **A local model is probabilistic.** The prompt and stroke reference strongly enforce the
  drawing language, but a hairstyle, overlapping pose or garment can still be simplified
  differently. Review every illustration before printing.
- **Faces are blanked on the raster.** Portraits and groups now leave the face empty; a
  pixel-level pass inside the face box removes marks, nostrils and most glasses the model
  adds. Hair and animal eyes are explicitly outside that rule.
- **Internal garment detail is the remaining hard limit.** The 4-step distilled model still
  draws some folds, buttons, pockets or printed stripes attached to the real contour. The
  audit cannot remove them without cutting the clothing outline or a genuine layer boundary,
  so it reports them and leaves the drawing intact. Reroll the seed for a cleaner garment.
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
