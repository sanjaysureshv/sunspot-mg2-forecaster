## Summary
<!-- Briefly describe what this pull request changes and why. -->

## Type of change
- [ ] Bug fix
- [ ] New feature / enhancement
- [ ] Calibration / scientific pipeline improvement
- [ ] Documentation update
- [ ] UI / styling update

## Checklist
- [ ] Ran `python -m py_compile app.py src/segmentation.py src/features.py src/demo_data.py src/ui_effects.py scripts/download_and_crop.py`
- [ ] Ran `python -m unittest discover -s tests -v` and all tests pass
- [ ] No raw `*.fits` / `*.fts` or `data/raw/` files are committed
- [ ] `SUIT_MgII_h` and `AIA_1600A` metadata and plate scales remain strictly separate
- [ ] Heavy offline dependencies were kept out of `requirements.txt` (use `requirements-offline.txt` if needed)
- [ ] Google Search Console `<meta name="google-site-verification" ...>` tags in `docs/index.html` remain intact
