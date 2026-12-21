# Installation

LineForge is a Windows 10/11 (64-bit) desktop application. There are three ways
to install it.

## 1. Windows installer (recommended)

1. Open the [Releases page](https://github.com/3Dlineart/Core-Repo/releases) and
   download `LineForge-Setup-x64.exe` from the latest release.
2. Double-click the file.
3. Choose the install folder (default
   `%LOCALAPPDATA%\Programs\LineForge`) and press **Install LineForge**.
4. Setup performs these steps and skips every step that is already done:

   | Step | What happens | Download |
   |---|---|---|
   | 1 | Copies the bundled application files | none |
   | 2 | Uses Python 3.10-3.14, or downloads the official embeddable Python 3.12 | ~10 MB |
   | 3 | Creates the environment in `%LOCALAPPDATA%\LineForge\.venv` | none |
   | 4 | Installs PyTorch (CUDA build, CPU wheel as fallback) and the packages | ~3-4 GB |
   | 5 | Downloads the face detector, the SAM checkpoint and the SegFormer masker for the default Hybrid engine | ~400 MB |
   | 6 | Optionally downloads FLUX.2 [klein] 4B for the AI illustration engine (you can uncheck this) | ~15.9 GB |
   | 7 | Creates shortcuts, registers the uninstall entry, copies the uninstaller | none |

5. Press **Launch LineForge**. Start Menu entries (`LineForge` and
   `Uninstall LineForge`) and an optional Desktop shortcut are created.

The AI illustration model is optional. Without it, the default **Hybrid** and
**Classic** engines work fully. You can download the model later in the app
under **Local AI settings**.

All downloads happen once. If a download is interrupted, run setup again: it
resumes and only fetches what is missing.

### Requirements during setup

- An internet connection for the downloads.
- About 25 GB of free disk space when you install the AI illustration model,
  or about 8 GB without it.
- Administrator rights are **not** needed; everything installs for the current
  user.

## 2. From source with `start.bat`

1. Install Python 3.12 or newer from <https://www.python.org/downloads/> and
   select **Add Python to PATH**.
2. Download or clone this repository.
3. Double-click `start.bat`. On the first run it creates `.venv`, installs the
   CUDA build of PyTorch and `requirements.txt`, and starts LineForge.
   Later runs start the app directly.

## 3. Manual developer setup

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

No NVIDIA GPU? Install the standard CPU wheel of PyTorch
(`pip install torch`) instead of the CUDA line. The default Hybrid engine
works, but it is slower.

## First launch

- LineForge opens with no account, no API key and no cloud connection.
- **Hybrid (photo)** is the default engine and needs the SAM checkpoint
  (`tools\fetch_sam.py`) for separate people and pets. Without it, the engine
  falls back to one outline per photograph.
- **AI illustration** needs the optional FLUX.2 [klein] 4B model. Open
  **Local AI settings** in the left sidebar to download and test it.
- **Classic** works with no model at all.

## Uninstall

Use **Settings > Apps > Installed apps > LineForge > Uninstall**, or run
`uninstall.exe` in the install folder.

Uninstall removes the application, shortcuts, the Python environment and the
registry entry. Your projects, settings and the AI model in
`%APPDATA%\LineForge` are kept. Run
`LineForge-Setup-x64.exe --uninstall --purge` to remove those too.

## Build the installer yourself

```bat
python -m pip install -r requirements.txt
python tools\build_installer.py
```

This writes `dist\LineForge-Setup-x64.exe`. Build it on Windows; PyInstaller
cannot cross-compile.
