# Configuration

LineForge stores everything for the current Windows user. Nothing is written
next to the application files and no secrets are needed.

## Where files live

| Path | Contents |
|---|---|
| `%LOCALAPPDATA%\Programs\LineForge` | Installed application (installer only) |
| `%LOCALAPPDATA%\LineForge\.venv` | Python environment with the packages |
| `%LOCALAPPDATA%\LineForge\runtime` | Embedded Python, only when no system Python was found |
| `%APPDATA%\LineForge\config.json` | Preferences: recent projects, last folders, window size, last settings |
| `%APPDATA%\LineForge\presets\` | Your saved presets (`.json`) |
| `%APPDATA%\LineForge\models\` | Downloaded model weights (SAM, SegFormer, FLUX.2 [klein] 4B) |
| `%APPDATA%\LineForge\ai_cache\` | Cached AI illustrations (keyed by content) |
| `%APPDATA%\LineForge\lineforge.log` | Application log |
| `%APPDATA%\LineForge\local_ai_usage.json` | Local history of generations (time, seed, resolution, precision) |

## Settings you can change

- **In the app:** engine, illustration style, width, thickness, depth,
  sculpture detail, face detail, image adjustments, presets, AI model,
  precision and resolution (Local AI settings).
- **Model download folder:** `%APPDATA%\LineForge\models` is fixed so the app,
  the installer and the tests agree. Move the whole `LineForge` folder if you
  need another drive.
- **Environment variables:**
  - `LINEFORGE_NO_INSTANCES=1` skips the SAM checkpoint (used by tests).
  - `QT_QPA_PLATFORM=offscreen` runs Qt without a window (used by CI).

## Model catalogue

| Model | Repository | Licence |
|---|---|---|
| AI illustration | `black-forest-labs/FLUX.2-klein-4B` | Apache-2.0 |
| Face detector | OpenCV Zoo `face_detection_yunet_2023mar.onnx` | MIT |
| Subject masker | `nvidia/segformer-b0-finetuned-ade-512-512` | See model card |
| SAM | Segment Anything ViT-B checkpoint | Apache-2.0 |

The app records the licence of each model in the catalogue and keeps the
downloaded licence files next to the weights.

## Command-line options

```bat
main.py [image or .lforge project]   open a file at start
main.py --probe [--json out.json]    report assets, presets and model state, no window
LineForge-Setup-x64.exe --check      report installer paths, no window
LineForge-Setup-x64.exe --uninstall  remove LineForge (add --purge to delete user data)
```
