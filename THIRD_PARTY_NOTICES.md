# Third-Party Licenses & Data Notices

The original source code in this repository is licensed under the [MIT License](LICENSE).
Below are the third-party software components, runtime dependencies, and solar data policies applicable to this project.

---

## 1. Adapted UI Component

### ThreeUI (`@designcodeio/threeui`) — MIT License
- **Component adapted:** `PredictiveArcCanvas` (`src/shaders/predictive-arc/predictiveArcRenderer.ts` and `PredictiveArcCanvas.tsx`), adapted into [src/ui_effects.py](src/ui_effects.py) as the bottom `predictive-arc` Canvas 2D renderer.
- **Source:** https://github.com/MengTo/threeui · https://threeui.com/source-code/predictive-arc.json
- **Copyright:** Copyright (c) Meng To / ThreeUI (`@designcodeio/threeui`)
- **License:** MIT License

```text
Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

---

## 2. Runtime Dependencies (`requirements.txt`)

This project installs (does not bundle) the following open-source Python packages at runtime:

| Package | License |
| :--- | :--- |
| `streamlit` | Apache License 2.0 |
| `astropy` | BSD 3-Clause License |
| `numpy` | BSD 3-Clause (with bundled 0BSD / MIT / Zlib / CC0-1.0 components) |
| `pandas` | BSD 3-Clause License |
| `scikit-learn` | BSD 3-Clause License |
| `matplotlib` | Matplotlib License (PSF / BSD-compatible) |

Optional local-only packages in `requirements-offline.txt` (`sunpy`, `drms`, `zeep`) are installed separately by the user under their respective upstream open-source licenses.

---

## 3. Solar Observatory Data Policies & Acknowledgments

No observatory FITS files are distributed inside this repository (the built-in demo uses synthetic generated cutouts in [src/demo_data.py](src/demo_data.py)). When uploading or analyzing external FITS observations, please follow the data policies of each mission archive:

- **ISRO Aditya-L1 SUIT (PRADAN / ISSDC):**
  - Portal: https://pradan.issdc.gov.in/al1
  - Policy: Science data products retrieved from ISSDC/PRADAN are intended for peaceful, non-commercial scientific research and educational use; redistribution or commercial exploitation of raw/calibrated data archives requires authorization from ISRO/ISSDC.
  - Required Acknowledgment: *"We acknowledge the use of data from the Aditya-L1 mission, retrieved from the Indian Space Science Data Centre (ISSDC) PRADAN portal."* (alongside payload/IUCAA SUIT instrument citations).

- **NASA SDO/HMI & SDO/AIA (Stanford JSOC / VSO):**
  - Portals: http://jsoc2.stanford.edu/ajax/exportdata.html · https://vso.solardata.ucsd.edu
  - Acknowledgment: Courtesy of NASA/SDO and the AIA, EVE, and HMI science teams.
