# LineForge release notes template

Copy this template for a new GitHub release. Replace `<version>` and the
sections. Do not publish an empty release or list files that are not attached.

---

## LineForge `<version>`

<One sentence: what this release is.>

### Downloads

- **LineForge-Setup-x64.exe** - Windows 10/11 (64-bit) installer
- **SHA256SUMS.txt** - SHA-256 checksum of the installer

### New features

- 

### Improvements

- 

### Bug fixes

- 

### Breaking changes / upgrade notes

- None, or describe what users must do.

### Known issues

- 

### Installation

1. Download `LineForge-Setup-x64.exe` and run it.
2. Press **Install LineForge**. Setup installs the app, Python, the packages
   and the local engines. The 15.9 GB AI illustration model is optional.
3. Press **Launch LineForge**.

### Requirements

- Windows 10/11, 64-bit.
- Hybrid and Classic engines work on CPU.
- Optional AI illustration engine: NVIDIA GPU (12 GB VRAM verified, 8 GB
  minimum for 4-bit) and 16 GB RAM.
- Internet during setup for packages and models.

### Verification

- Test suite: passed in the Release workflow for tag `<version>`.
- Installer built by `.github/workflows/release.yml`.
- Checksum: see `SHA256SUMS.txt`.
