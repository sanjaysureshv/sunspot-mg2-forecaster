# Predictive Modeling of Sunspot Morphodynamics and Mg II h Chromospheric Emission Using SDO/HMI and Aditya-L1 SUIT

[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://sunspot-mg2-forecaster.streamlit.app/)
[![Project Page](https://img.shields.io/badge/Docs-GitHub%20Pages-ea580c.svg)](https://sanjaysureshv.github.io/sunspot-mg2-forecaster/)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24866450.svg)](https://doi.org/10.5281/zenodo.24866450)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-orange.svg)](LICENSE)

A lightweight Python heliophysics pipeline and **Streamlit** web application for tracking solar active-region sunspot umbral/penumbral area evolution from **SDO/HMI continuum intensity** FITS cutouts, quantifying chromospheric excess emission in **Mg II h (~280.3 nm / NB04)** from **Aditya-L1 SUIT** (or **SDO/AIA 1600 Å**), computing temporal rate-of-change features ($dA_u/dt$, $dA_{\text{total}}/dt$, $dE_{\text{MgII}}/dt$), and forecasting near-term active-region evolution against a **persistence baseline**.

> **Access Online or Locally:** You can use the hosted web app directly online at **https://sunspot-mg2-forecaster.streamlit.app/** without installing anything, or host and run it locally on your own computer using the steps below.

![Sunspot Morphodynamics & Mg II h Forecaster Dashboard](assets/dashboard-preview.png)

> **Scientific Scope:** Continuum and UV/chromospheric intensity metrics track active-region area and emission evolution; they do **not** predict exact flare timing or magnitude. Instrument metadata (`SUIT_MgII_h` vs. `AIA_1600A`) and WCS plate scales are always kept strictly separate.

---

## Repository Structure

```text
├── .github/
│   ├── ISSUE_TEMPLATE/           # Structured bug report & feature request forms
│   └── pull_request_template.md  # Pull request checklist
├── .streamlit/
│   └── config.toml               # AMOLED black theme, dark-orange accents, and rounded layout tokens
├── assets/
│   └── dashboard-preview.png     # Web application preview screenshot
├── app.py                        # Streamlit web interface (demo, FITS upload, CSV upload, charts, export)
├── docs/
│   ├── index.html                # GitHub Pages SEO landing page with meta tags & JSON-LD schema
│   ├── robots.txt                # Search engine crawler directives
│   └── sitemap.xml               # XML sitemap for Google Search Console
├── CITATION.cff                  # Citation metadata with Zenodo DOI for academic referencing
├── CODE_OF_CONDUCT.md            # Community conduct guidelines
├── CONTRIBUTING.md               # Guide for reporting issues and submitting pull requests
├── LICENSE                       # MIT License
├── THIRD_PARTY_NOTICES.md        # Third-party component (ThreeUI), library, and data policy notices
├── requirements.txt              # Slim runtime dependencies for Streamlit Community Cloud
├── requirements-offline.txt      # Optional SunPy Fido dependencies for local FITS downloading
├── .gitignore                    # Excludes *.fits, raw downloads, local backups, and .venv from Git
├── README.md
├── scripts/
│   └── download_and_crop.py      # Offline SunPy Fido + Cutout2D helper (HMI + AIA 1600 Å)
├── src/
│   ├── __init__.py
│   ├── segmentation.py           # Header WCS mu=cos(theta), exact plate scale km^2, HMI & SUIT masks
│   ├── features.py               # Quality-aware temporal derivatives, lag matrix, Ridge vs. persistence
│   ├── demo_data.py              # Built-in lightweight paired synthetic cutout sequence
│   └── ui_effects.py             # Bottom PredictiveArc canvas, frosted input dock, glass cards, scroll fix
└── tests/
    └── test_pipeline.py          # Unit tests for area math, mask direction, quality flags, forecasting
```

---

## How to Download Solar Data Online (Free Archives)

To run the app on real solar active-region observations, download paired **SDO/HMI continuum** FITS files and **Aditya-L1 SUIT Mg II h** (or **SDO/AIA 1600 Å**) FITS files from the free public portals below.

### 1. Primary Source: ISRO PRADAN (Aditya-L1 SUIT Data)

The official archive for calibrated **Aditya-L1 SUIT** observations is the **PRADAN** portal hosted by the Indian Space Science Data Centre (**ISSDC**).

1. **Open the PRADAN Aditya-L1 portal:**
   - Visit https://pradan.issdc.gov.in/al1 (or mirror https://pradan1.issdc.gov.in/al1, also linked from https://www.issdc.gov.in).
2. **Create a free account and sign in:**
   - Click **Register / Sign Up** if you are a new user, verify your account, and log in.
3. **Select payload and data level:**
   - Choose payload **SUIT** (*Solar Ultraviolet Imaging Telescope*).
   - Select **Level-1** calibrated science-ready FITS data.
   - Filter by bandpass **NB04 (Mg II h, ~280.3 nm)** (full-disk or Region-of-Interest / ROI cutouts).
4. **Search and download:**
   - Enter your target observation **Start / End UTC time** covering the active region you want to study.
   - Preview the search results, select matching timestamps, and download the `.fits` files.
   - *(Note: When publishing results, include ISSDC's required Aditya-L1 / SUIT acknowledgment.)*

---

### 2. Free Alternative Sites (SDO/HMI Continuum & SDO/AIA 1600 Å)

You always need **SDO/HMI continuum** FITS files to pair with SUIT—and you can also use **SDO/AIA 1600 Å** from these same free NASA/Stanford archives as an alternative UV/chromospheric channel:

#### Option A: Stanford JSOC Web Export (Recommended for Custom Cutouts)
1. **Check available timestamps (`Lookdata`):**
   - Open http://jsoc.stanford.edu/ajax/lookdata.html and enter one of these series:
     - `hmi.Ic_720s` (SDO/HMI 12-minute continuum intensity) or `hmi.Ic_45s` (45-second cadence)
     - `aia.lev1_uv_24s` (SDO/AIA 24-second UV; filter wavelength `1600`)
2. **Export FITS files or active-region cutouts (`Exportdata`):**
   - Open http://jsoc2.stanford.edu/ajax/exportdata.html.
   - Enter a record-set query, for example:
     - `hmi.Ic_720s[2025.07.31_00:00:00_TAI/5d@12h]`
     - `aia.lev1_uv_24s[2025.07.31_00:00:00_TAI/5d@12h][1600]`
   - Choose protocol **`FITS`**, and optionally enable **`im_patch`** to request pre-cropped active-region cutouts (smaller and faster than full-disk 4k×4k FITS).
   - Enter your registered JSOC email address and submit. JSOC emails a direct download link once staging completes.

#### Option B: Virtual Solar Observatory (VSO)
1. Open https://vso.solardata.ucsd.edu.
2. Enter your **Start Time** and **End Time** (UTC).
3. Select **Instrument**:
   - `HMI` (Observable: `Intensity` / continuum)
   - `AIA` (Wavelength: `1600` Å)
4. Click **Search**, select the matching time steps, and request/download the FITS files directly.

#### Option C: Automated Python Script (`scripts/download_and_crop.py`)
For repeatable local downloads with automatic active-region cropping and CSV export:

```bash
pip install -r requirements-offline.txt
python scripts/download_and_crop.py ^
  --start 2025-07-31T00:00 ^
  --end 2025-08-05T00:00 ^
  --cadence-hours 12 ^
  --tx -120 --ty 180 --fov-arcsec 180
```

This downloads `hmi.Ic_720s` and `aia.lev1_uv_24s` (1600 Å) into `data/raw/` (gitignored), crops lightweight cutouts into `data/cutouts/`, and generates `data/cutouts/active_region_timeseries.csv` ready to upload into the app.

---

## Recommendations & Usage Tips

- **Paired FITS Workflow:** Pair each SDO/HMI continuum cutout with a matching-timestamp chromospheric file (`SUIT_MgII_h` from PRADAN or `AIA_1600A` from JSOC/VSO), sorted by timestamp/filename, and upload them under **Upload Paired FITS Cutouts**.
- **Full-Disk Auto-Cropping:** When uploading full-disk FITS (`>= 1024 px`), keep **Auto-center on darkest sunspot (WCS FOV)** enabled (`160 arcsec` default) so quiet-sun normalization ($I_{\text{QS}}$) measures the local active region rather than the entire solar disk.
- **Keep Instruments Separate:** Never mix `SUIT_MgII_h` and `AIA_1600A` files inside the same uploaded series; the app enforces instrument separation to keep WCS plate scales and bandpasses physically consistent.
- **Default Frame Inspection (`Inspect frame = 7`):** The segmentation viewer defaults to frame `7` (`Flag=OK`) so both SDO/HMI and SUIT Mg II h display complete active-region contours immediately (frame `8` in the built-in demo intentionally illustrates `Low valid pixel coverage` quality flagging).
- **Cloud Deployment Performance:** Keep raw full-disk FITS downloads offline (`data/raw/` is gitignored) and upload cropped cutouts or CSVs in the web UI so Streamlit Community Cloud stays fast and within memory limits.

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

## Hosting Locally (Step-by-Step)

You can run the full application on your own machine (`http://localhost:8501`) or expose it on your local network.

### 1. Prerequisites
- **Python 3.10+** installed (`python --version`)
- **Git** installed (`git --version`)

### 2. Clone the Repository
```bash
git clone https://github.com/sanjaysureshv/sunspot-mg2-forecaster.git
cd sunspot-mg2-forecaster
```

### 3. Create a Virtual Environment & Install Dependencies

**Windows (PowerShell):**
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install --upgrade pip
pip install -r requirements.txt
```

**macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

*(Optional: If you also want to run `scripts/download_and_crop.py` to fetch SDO FITS files via SunPy `Fido`, install `pip install -r requirements-offline.txt`.)*

### 4. Verify with Unit Tests
```bash
python -m unittest discover -s tests -v
```

### 5. Start the Local Streamlit Server
```bash
streamlit run app.py
```
Open **http://localhost:8501** in your browser.

**Optional — Custom Port or Local Network (LAN) Access:**
```bash
# Run on a custom port (e.g. 8502) or allow other devices on your Wi-Fi/LAN to connect:
streamlit run app.py --server.port 8501 --server.address 0.0.0.0
```
Other devices on the same network can then access `http://<your-local-ip>:8501`.

---

## Contributing

Contributions are welcome! Please read [CONTRIBUTING.md](CONTRIBUTING.md) and our [Code of Conduct](CODE_OF_CONDUCT.md) before opening a pull request. You can also report bugs or suggest features via [GitHub Issues](https://github.com/sanjaysureshv/sunspot-mg2-forecaster/issues) or join conversations in [GitHub Discussions](https://github.com/sanjaysureshv/sunspot-mg2-forecaster/discussions).

---

## Topics & Keywords

`aditya-l1` · `isro` · `pradan` · `issdc` · `suit` · `mg-ii-h` · `nb04` · `sdo-hmi` · `hmi.Ic_720s` · `sdo-aia` · `aia-1600` · `solar-physics` · `heliophysics` · `space-weather` · `astrophysics` · `sunspot` · `sunspot-segmentation` · `umbra` · `penumbra` · `chromosphere` · `plage` · `fits` · `wcs` · `astropy` · `sunpy` · `scikit-learn` · `ridge-regression` · `time-series-forecasting` · `streamlit` · `python`

---

## Citation

If you use this pipeline or web application in research, reports, or coursework, please cite the archived release (`v1.0.0`):

```bibtex
@software{sanjaysureshv_2026_sunspot_mg2_forecaster,
  author       = {sanjaysureshv},
  title        = {Predictive Modeling of Sunspot Morphodynamics and Mg II h Chromospheric Emission Using SDO/HMI and Aditya-L1 SUIT},
  year         = 2026,
  version      = {v1.0.0},
  publisher    = {Zenodo},
  doi          = {10.5281/zenodo.24866450},
  url          = {https://doi.org/10.5281/zenodo.24866450}
}
```

---

## Acknowledgments & License

- **Aditya-L1 SUIT:** We acknowledge the use of data from the Aditya-L1 mission, retrieved from the Indian Space Science Data Centre (**ISSDC**) **PRADAN** portal (Solar Ultraviolet Imaging Telescope developed with IUCAA and partner institutions).
- **SDO/HMI & SDO/AIA:** Courtesy of NASA/SDO and the HMI/AIA science teams via Stanford **JSOC** and **VSO**.
- **UI Effect:** Bottom `PredictiveArc` visual effect adapted from **ThreeUI** (`@designcodeio/threeui`, MIT License).
- Released under the [MIT License](LICENSE). See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for third-party licenses and mission data notices.
