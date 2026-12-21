## Summary

<!-- What does this pull request change and why? -->

## Changes made

- 
- 

## Related issues

<!-- e.g. Closes #12, Relates to #34 -->

## Testing performed

<!-- Commands you ran and what you saw. Do not claim tests you did not run. -->

- [ ] `python -m pytest -q` passes
- [ ] Checked the main workflow in the app (import -> generate -> 3D preview -> export)
- [ ] Built the installer (`python tools/build_installer.py`) when packaging changed
- [ ] `python main.py --probe` passes

## Screenshots

<!-- Before/after screenshots or a short clip for UI and result changes. -->

## Checklist

- [ ] The change is focused and does not mix unrelated refactoring
- [ ] The 2D preview, SVG and STL still use the same geometry
- [ ] No model weights, `*.stl` exports, `debug_*` files, secrets, local paths or `.venv` are committed
- [ ] New third-party models or libraries are listed in `CREDITS.md` with their licence
- [ ] Documentation is updated when behaviour changes
- [ ] I followed the Code of Conduct
