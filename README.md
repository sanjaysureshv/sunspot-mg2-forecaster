# Predictive Modeling of Sunspot Morphodynamics and Mg II h Chromospheric Emission Using SDO/HMI and Aditya-L1 SUIT

A lightweight scientific pipeline and Streamlit web application for tracking sunspot umbral/penumbral area evolution from **SDO/HMI continuum intensity** FITS cutouts, quantifying chromospheric excess emission in **Mg II h (~280.3 nm / NB04)** from **Aditya-L1 SUIT** (or **SDO/AIA 1600 Å** when ISRO PRADAN is unavailable), computing temporal rate-of-change features ($dA_u/dt$, $dA_{\text{total}}/dt$, $dE_{\text{MgII}}/dt$), and forecasting near-term active-region evolution against a **persistence baseline**.

> **Scientific Scope:** Continuum and UV/chromospheric intensity metrics track active-region area and emission evolution; they do **not** predict exact flare timing or magnitude. Instrument metadata (`SUIT_MgII_h` vs. `AIA_1600A`) and WCS plate scales are always kept strictly separate.

---

## Repository Structure

```text
├── app.py                        # Streamlit web interface (demo, FITS upload, CSV upload, charts, export)
├── requirements.txt              # Slim runtime dependencies for Streamlit Community Cloud
├── requirements-offline.txt      # Optional SunPy Fido dependencies for local FITS downloading
├── .gitignore                    # Excludes *.fits and raw downloads from Git
├── README.md
├── scripts/
│   └── download_and_crop.py      # Offline SunPy Fido + Cutout2D helper (HMI + AIA 1600 A)
├── src/
│   ├── __init__.py
│   ├── segmentation.py           # Header WCS mu=cos(theta), exact plate scale km^2, HMI & SUIT masks
│   ├── features.py               # Quality-aware temporal derivatives, lag matrix, Ridge vs. persistence
│   └── demo_data.py              # Built-in lightweight paired synthetic cutout sequence
└── tests/
    └── test_pipeline.py          # Unit tests for area math, mask direction, quality flags, forecasting
```

---

## Key Calibration & Bug Fixes Implemented

1. **Exact Plate-Scale & Area Calculation (`src/segmentation.py`):**
   - Uses exact FITS header `|CDELT1| * |CDELT2|` (supporting `arcsec` or `deg` via `CUNIT1`/`CUNIT2`) and `DSUN_OBS` (`km/arcsec = DSUN_OBS / (1000 * 206264.8062)`), fixing the earlier `(km_per_arcsec / 2)**2` bug.
   - Applies heliocentric foreshortening de-projection: $A_{\text{corr}} = A_{\text{proj}} / \max(\mu, 0.1)$, where $\mu = \cos\theta$ is estimated from WCS (`CRVAL`, `CRPIX`, `CDELT`, `RSUN_OBS` / `DSUN_OBS`).
2. **Quiet-Sun Normalization & Mask Directions (`src/segmentation.py`):**
   - SDO/HMI continuum normalizes by $I_{\text{QS}}$ with `umbra <= 0.45` and `0.45 < penumbra <= 0.85`.
   - Chromospheric cutouts (`SUIT_MgII_h` / `AIA_1600A`) normalize by `EXPTIME` (when available) and $I_{\text{QS}}$, separating dark umbral cores (`<= umbra_thresh`) from bright plage (`>= plage_thresh`) so bright plage is never inverted as dark pixels.
3. **Coverage Quality Flagging (`src/segmentation.py` & `src/features.py`):**
   - Low-coverage frames and sudden single-frame dropouts are flagged (`quality_ok=False`) and excluded from finite-difference derivatives ($dA_u/dt$, $dA_{\text{total}}/dt$, $dE_{\text{MgII}}/dt$) and lag windows.
4. **Offline Cutouts (`scripts/download_and_crop.py`):**
   - Uses `astropy.nddata.Cutout2D` and reads `cutout.data` directly as a 2D array (fixing `cutout.data[0]`).

---

## Quick Start (Local)

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# Run unit tests
python -m unittest discover -s tests -v

# Launch the Streamlit app
streamlit run app.py
```

---

## Offline Data Acquisition (When PRADAN Is Unavailable)

Heavy full-disk FITS downloads stay offline so Streamlit Community Cloud never hits timeouts or memory limits:

```bash
pip install -r requirements-offline.txt
python scripts/download_and_crop.py ^
  --start 2025-07-31T00:00 ^
  --end 2025-08-05T00:00 ^
  --cadence-hours 12 ^
  --tx -120 --ty 180 --fov-arcsec 180
```

This downloads `hmi.Ic_720s` and `aia.lev1_uv_24s` (1600 Å) into `data/raw/` (gitignored), crops lightweight cutouts into `data/cutouts/`, and exports `data/cutouts/active_region_timeseries.csv` ready to upload into the app.

---

## Deploying to GitHub & Streamlit Community Cloud

1. Initialize Git, commit code (`.gitignore` excludes `*.fits` and `data/raw/`), and push to `github.com/sanjaysureshv/sunspot-mg2-forecaster`.
2. In Streamlit Community Cloud, select your repository, branch `main`, and set the main file path to `app.py`.
3. The app launches immediately with the built-in demo sequence and accepts uploaded FITS cutouts or CSVs.
