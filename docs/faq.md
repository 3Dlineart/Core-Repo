# Frequently asked questions

### Is LineForge really free?

Yes. The code is open source under the Apache-2.0 licence and the app has no
account, subscription, credits or paid API. Optional AI models are free from
Hugging Face under their own licences (Apache-2.0 for FLUX.2 [klein] 4B and
SAM).

### Does my photo leave my computer?

No. Image processing, both local AI engines and the 3D generation run on your
computer. The only network traffic is downloading the packages and models.

### Do I need an NVIDIA GPU?

No for the default **Hybrid** and **Classic** engines; they run on CPU too
(slower). Yes, a 12 GB NVIDIA GPU is recommended for the optional **AI
illustration** engine.

### Which download do I need?

For the installer: `LineForge-Setup-x64.exe`. The setup downloads the rest.
The AI model download (15.9 GB) is optional and can be skipped or done later
in the app.

### Why is there more than one engine?

- **Hybrid** (default) draws the real outline of each person and pet in the
  photo. It is fast and never invents content.
- **AI illustration** redraws the photo with a local diffusion model. It can
  give richer faces and clothing, but it is slower and needs the model.
- **Classic** is the original edge-based engine and needs nothing.

### Is the STL really printable, or just a preview?

The STL is the same geometry as the 3D preview. It is checked before export:
one connected body, watertight, consistent winding, no degenerate faces. The
export dialog shows the numbers.

### How do I get a stronger or cleaner line?

Use Minimal, Balanced or Detailed under **Illustration style**, change the
line thickness, or use **Erase** on lines you do not want. For the AI engine,
**Regenerate line art** produces a new variation.

### Can I use my models commercially?

LineForge's own code is Apache-2.0. The models keep their own licences; see
[CREDITS.md](../CREDITS.md). FLUX.2 [klein] 4B and SAM are Apache-2.0, which
permits commercial use. Check the model licence files before redistributing
weights.

### Where are my files stored?

Projects are `.lforge` files wherever you save them. Settings, presets and
models live in `%APPDATA%\LineForge`; see
[configuration.md](configuration.md).

### How do I uninstall?

**Settings > Apps > Installed apps > LineForge > Uninstall**, or run
`uninstall.exe` in the install folder. Your projects and model are kept
unless you uninstall with `--purge`.

### Does LineForge work on Linux or macOS?

It is built and tested for Windows. The Python source is portable, so an
experienced user can try it, but no support is promised.

### Why does the 2D face look empty?

The Hybrid and Classic outline styles draw only a few simple features (eyes,
nose, mouth) on purpose. Use the Classic **Detailed** face mode or the AI
illustration engine if you want a more detailed face.

### How do I report a bug or ask a question?

See [SUPPORT.md](../SUPPORT.md). Bugs, installation problems and AI output
problems each have their own issue template.
