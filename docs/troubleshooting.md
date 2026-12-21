# Troubleshooting

The app writes a log to `%APPDATA%\LineForge\lineforge.log`. Setup writes its
model download log to `%APPDATA%\LineForge\installer_download.log`.

| Symptom | Cause | Fix |
|---|---|---|
| Setup window does not open | Another setup window is running, or the file was blocked by Windows | Check the taskbar. Right-click the EXE > Properties > **Unblock** if shown, then run it again. |
| Setup stops at packages | No internet, a proxy, or a full disk | Free space, check the connection, then press **Retry**. Finished steps are skipped. |
| Model download stays incomplete | Connection dropped | Run setup again (it resumes), or download the model later in **Local AI settings**. |
| "Model is not installed" in the app | The optional AI model is missing | Press **Download model** in Local AI settings, or use **Hybrid (photo)**. |
| GPU row says CPU / no CUDA | The CPU wheel of PyTorch is installed or no NVIDIA GPU is present | Install the CUDA PyTorch build (see [installation.md](installation.md)) and restart. Hybrid works on CPU, slower. |
| "GPU ran out of memory" | Not enough VRAM for the chosen resolution | Close other GPU apps, choose 768 px, keep 4-bit precision. |
| Hybrid merges people or a pet | SAM checkpoint is missing or returns one mask | Run `tools\fetch_sam.py`. For a group photo, try **AI illustration** or the **Minimal** style. |
| The drawing has extra lines | AI or Classic added detail | Use **Erase** on the 2D line view, or regenerate with another seed. |
| A line ends in a small loop | Old projects created before 2.0 | Re-vectorise or regenerate; new models trim end loops automatically. |
| SVG / STL export is disabled | No valid model or line yet | Generate a line art first. Read the red validation message. |
| STL export blocked | Mesh is not watertight or has several bodies | Adjust width or line thickness; the validation line names the problem. |
| App does not start with `start.bat` | Batch file blocked, or dependencies incomplete | Run `\.venv\Scripts\python.exe main.py` in a terminal to see the error. |
| The portrait's face is blank | By design, the Hybrid engine draws only simple features | Use the **Detailed** face mode for the Classic engine, or the AI illustration engine. |
| Slicer says the model is too tall | CLI slicing limit near 100 mm | Slice in the full Bambu Studio / PrusaSlicer interface, or reduce Width. |

Still stuck? Open an issue with the **Bug report** or **Installation problem**
template: <https://github.com/3Dlineart/Core-Repo/issues/new/choose>
