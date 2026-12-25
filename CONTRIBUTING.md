# Contributing to Sunspot Morphodynamics & Mg II h Forecaster

Thank you for your interest in contributing! Bug reports, documentation improvements, FITS compatibility fixes, calibration checks, and feature pull requests are all welcome.

---

## Ways to Contribute

- **Report a bug or FITS edge case:** Open a [Bug report](https://github.com/sanjaysureshv/sunspot-mg2-forecaster/issues/new?template=bug_report.yml) (include instrument header details without committing large `.fits` files).
- **Suggest a feature or scientific improvement:** Open a [Feature request](https://github.com/sanjaysureshv/sunspot-mg2-forecaster/issues/new?template=feature_request.yml) or start a thread in [GitHub Discussions](https://github.com/sanjaysureshv/sunspot-mg2-forecaster/discussions).
- **Submit code or documentation:** Follow the pull request workflow below.

---

## Local Development Setup

```bash
git clone https://github.com/<your-username>/sunspot-mg2-forecaster.git
cd sunspot-mg2-forecaster

python -m venv .venv
# Windows (PowerShell):
.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

pip install --upgrade pip
pip install -r requirements.txt
```

Run the existing unit tests and syntax checks before editing:

```bash
python -m py_compile app.py src/segmentation.py src/features.py src/demo_data.py src/ui_effects.py scripts/download_and_crop.py
python -m unittest discover -s tests -v
```

---

## Contribution Guidelines

1. **Fork & branch:** Create a descriptive feature branch from `main` (for example, `fix/suit-wcs-edge-case` or `docs/add-ar-example`).
2. **Keep large data out of Git:** Never commit raw `*.fits`, `*.fits.gz`, `*.fts`, or `data/raw/` downloads (they are already ignored by `.gitignore`). Use small synthetic test arrays in `tests/` instead.
3. **Preserve scientific accuracy & separation:**
   - Keep `SUIT_MgII_h` and `AIA_1600A` metadata, WCS plate scales, and calibration strictly separate.
   - Maintain heliocentric foreshortening de-projection (`mu = cos(theta)`) and coverage quality flags (`quality_ok`).
   - Do not claim exact flare timing or magnitude prediction from continuum/UV intensity features alone.
4. **Keep Cloud builds lightweight:** Add heavy acquisition libraries (like `sunpy` or `drms`) to `requirements-offline.txt`, not `requirements.txt`.
5. **Respect licenses & data notices:** Keep [LICENSE](LICENSE) unchanged and update [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) if adding or adapting third-party code.
6. **Add tests:** Include unit tests in `tests/test_pipeline.py` for any change to `src/segmentation.py` or `src/features.py`.
7. **Keep Google Search Console verification intact:** Do not remove the `<meta name="google-site-verification" ...>` tags from `docs/index.html`.

---

## Pull Request Process

1. Run `python -m py_compile ...` and `python -m unittest discover -s tests -v` locally and confirm all tests pass.
2. Push your branch to your fork and open a **Pull Request** against `main`.
3. Fill out the PR checklist and explain what changed and why.
4. Wait for the **CI** check to pass and address any review feedback.

By participating in this project, you agree to abide by the [Code of Conduct](CODE_OF_CONDUCT.md).
